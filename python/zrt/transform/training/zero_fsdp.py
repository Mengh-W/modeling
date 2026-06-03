from __future__ import annotations

from python.zrt.ir.graph import OpGraph
from python.zrt.ir.node import OpNode
from python.zrt.ir.edge import Edge
from python.zrt.ir.types import TensorMeta, DType
from python.zrt.transform.base import GraphPass
from python.zrt.transform.context import TransformContext


class ZeroFSDPPass(GraphPass):
    """ZeroFSDPPass for ZeRO/FSDP sharding annotations."""
    name = "zero_fsdp"

    def run(self, graph: OpGraph, ctx: TransformContext) -> OpGraph:
        """Run ZeroFSDPPass on the graph.
        
        Args:
            graph: Input OpGraph
            ctx: TransformContext with training config
            
        Returns:
            New OpGraph with Zero/FSDP annotations
        """
        g = graph.clone()
        if not ctx.training:
            return g
        
        z = ctx.training.zero_stage
        dp = ctx.parallel.dp
        
        if dp <= 1:
            return g
        
        # shard factors per memory bucket
        g.metadata["zero"] = {
            "stage": z,
            "weight_shard": dp if z >= 3 else 1,
            "grad_shard": dp if z >= 2 else 1,
            "optstate_shard": dp if z >= 1 else 1,
        }
        
        # ZeRO-3 / FSDP: insert per-layer communication
        # Forward:  all_gather before each layer (gather sharded weights)
        # Backward: all_gather before each layer + reduce_scatter after
        if z >= 3:
            self._insert_fsdp_ag(g, ctx)
        
        return g

    def _insert_fsdp_ag(self, graph: OpGraph, ctx: TransformContext):
        """Insert FSDP all-gather / reduce-scatter collectives for ZeRO-3.

        Forward:  all_gather before first fwd node (gather sharded weights).
        Backward: all_gather before first bwd node (re-gather weights) +
                  reduce_scatter after last bwd node (scatter gradients).

        Args:
            graph: OpGraph to modify
            ctx: TransformContext with training config
        """
        dp = ctx.parallel.dp

        layers = self._get_layers(graph)

        for layer in layers:
            fwd_nodes = [
                n for n in graph.topo_sort()
                if self._node_in_layer(n, layer)
                and n.annotations.get("phase") == "fwd"
            ]
            bwd_nodes = [
                n for n in graph.topo_sort()
                if self._node_in_layer(n, layer)
                and n.annotations.get("phase") == "bwd"
            ]

            if fwd_nodes:
                first_fwd = fwd_nodes[0]
                
                # Calculate total weight bytes for this layer
                # Parameters are nodes with "is_param" annotation
                param_nodes = [
                    n for n in graph.nodes.values()
                    if self._node_in_layer(n, layer) and n.annotations.get("is_param")
                ]
                
                weight_bytes = sum(
                    sum(o.mem_bytes for o in n.outputs)
                    for n in param_nodes
                )
                
                # Create a representative TensorMeta for the communication volume
                weight_tensor = TensorMeta(
                    id=f"fsdp_weights_{layer}",
                    shape=(weight_bytes,),
                    dtype=DType.BF16,
                    mem_bytes=weight_bytes,
                )
                
                layer_id = self._logical_layer_id(layer)
                ag_fwd_id = f"comm_fsdp_ag_{layer_id}_{first_fwd.id}"
                ag_fwd = OpNode(
                    id=ag_fwd_id,
                    op_type="comm.all_gather",
                    inputs=[weight_tensor],
                    outputs=[weight_tensor],
                    attrs={
                        "group_size": dp,
                        "collective": "all_gather",
                        "role": "fsdp_ag",
                    },
                    scope=first_fwd.scope,
                    category="communication",
                )
                ag_fwd.annotations["inserted_by"] = "zero_fsdp_pass"
                ag_fwd.annotations["phase"] = "fwd"
                self._prepend_comm(graph, first_fwd.id, ag_fwd)

            if bwd_nodes:
                first_bwd = bwd_nodes[0]
                last_bwd = bwd_nodes[-1]
                
                # 1. Backward AllGather: gather weights for gradient computation
                # (Same weights as forward pass)
                param_nodes = [
                    n for n in graph.nodes.values()
                    if self._node_in_layer(n, layer) and n.annotations.get("is_param")
                ]
                weight_bytes = sum(
                    sum(o.mem_bytes for o in n.outputs)
                    for n in param_nodes
                )
                weight_tensor = TensorMeta(
                    id=f"fsdp_weights_bwd_{layer}",
                    shape=(weight_bytes,),
                    dtype=DType.BF16,
                    mem_bytes=weight_bytes,
                )
                
                layer_id = self._logical_layer_id(layer)
                ag_bwd_id = f"comm_fsdp_ag_bwd_{layer_id}_{first_bwd.id}"
                ag_bwd = OpNode(
                    id=ag_bwd_id,
                    op_type="comm.all_gather",
                    inputs=[weight_tensor],
                    outputs=[weight_tensor],
                    attrs={
                        "group_size": dp,
                        "collective": "all_gather",
                        "role": "fsdp_ag_bwd",
                    },
                    scope=first_bwd.scope,
                    category="communication",
                )
                ag_bwd.annotations["inserted_by"] = "zero_fsdp_pass"
                ag_bwd.annotations["phase"] = "bwd"
                self._prepend_comm(graph, first_bwd.id, ag_bwd)

                # 2. Backward ReduceScatter: scatter computed gradients
                grad_bytes = sum(
                    o.mem_bytes for n in bwd_nodes for o in n.outputs
                    if hasattr(o, 'mem_bytes')
                )
                grad_tensor = TensorMeta(
                    id=f"fsdp_grads_{layer}",
                    shape=(grad_bytes,),
                    dtype=DType.BF16,
                    mem_bytes=grad_bytes,
                )
                
                layer_id = self._logical_layer_id(layer)
                rs_id = f"comm_fsdp_rs_{layer_id}_{last_bwd.id}"
                rs = OpNode(
                    id=rs_id,
                    op_type="comm.reduce_scatter",
                    inputs=[grad_tensor],
                    outputs=[grad_tensor],
                    attrs={
                        "group_size": dp,
                        "collective": "reduce_scatter",
                        "role": "fsdp_rs",
                    },
                    scope=last_bwd.scope,
                    category="communication",
                )
                rs.annotations["inserted_by"] = "zero_fsdp_pass"
                rs.annotations["phase"] = "bwd"
                self._rewire(graph, last_bwd.id, rs)

    def _get_layers(self, graph: OpGraph) -> list[str]:
        """Get logical transformer-layer identifiers from the graph.

        Prefer the normalized ``OpNode.layer`` field when it is available.
        Training CLI runs may use LayerProfile/typical-layer capture: for
        example ``--layers 4`` on DeepSeek-V3 captures two representative
        physical layers (dense + MoE) but the user-visible trace still models
        four traced layers.  ZeRO-3 FSDP communication is a per-logical-layer
        effect, so synthesize logical layer entries and map them onto captured
        representative layers when needed.
        """
        layer_ids = {
            str(node.layer)
            for node in graph.nodes.values()
            if node.layer not in (None, "") and not node.op_type.startswith("comm.")
        }
        if layer_ids:
            ordered = sorted(layer_ids, key=lambda x: (not x.isdigit(), x))
            expected = int(graph.metadata.get("num_layers_traced") or 0)
            if expected > len(ordered):
                # Round-robin logical traced layers over captured representatives.
                # The logical prefix keeps comm node ids unique; the representative
                # suffix tells _node_in_layer which real nodes to attach to.
                return [
                    f"layer:{i}@rep:{ordered[i % len(ordered)]}"
                    for i in range(expected)
                ]
            return [f"layer:{lid}@rep:{lid}" for lid in ordered]

        layers = set()
        for node in graph.nodes.values():
            scope = node.scope or ""
            parts = scope.split(".")
            for i, part in enumerate(parts):
                if part == "layers" and i + 1 < len(parts):
                    layers.add(".".join(parts[:i + 2]))
                    break
        ordered_scopes = sorted(layers)
        expected = int(graph.metadata.get("num_layers_traced") or 0)
        if ordered_scopes and expected > len(ordered_scopes):
            return [
                f"logical_scope:{i}@rep:{ordered_scopes[i % len(ordered_scopes)]}"
                for i in range(expected)
            ]
        return ordered_scopes

    def _logical_layer_id(self, layer_scope: str) -> str:
        """Return a filesystem/id-safe logical layer id for inserted comm nodes."""
        logical = layer_scope.split("@rep:", 1)[0]
        return (logical.replace(":", "_")
                       .replace(".", "_")
                       .replace("/", "_"))

    def _node_in_layer(self, node: OpNode, layer_scope: str) -> bool:
        """Check if a node belongs to the captured representative layer."""
        if layer_scope.startswith("layer:"):
            rep = layer_scope.split("@rep:", 1)[1] if "@rep:" in layer_scope else layer_scope.split(":", 1)[1]
            return str(node.layer) == rep
        if layer_scope.startswith("logical_scope:") and "@rep:" in layer_scope:
            rep_scope = layer_scope.split("@rep:", 1)[1]
            return (node.scope or "").startswith(rep_scope)
        return (node.scope or "").startswith(layer_scope)

    def _prepend_comm(self, g: OpGraph, dst_id: str, comm_node: OpNode):
        """Insert comm_node between all predecessors of dst_id and dst_id itself.
        
        Args:
            g: OpGraph to modify
            dst_id: ID of the destination node
            comm_node: Communication node to insert
        """
        in_edges = [e for e in g.edges if e.dst == dst_id]
        g.edges = [e for e in g.edges if e.dst != dst_id]

        # Add the comm node
        g.nodes[comm_node.id] = comm_node

        # predecessors → comm
        for e in in_edges:
            g.edges.append(Edge(
                src=e.src, src_idx=e.src_idx,
                dst=comm_node.id, dst_idx=e.dst_idx,
                tensor=e.tensor,
            ))

        # comm → dst
        for i, out_tensor in enumerate(comm_node.outputs):
            g.edges.append(Edge(
                src=comm_node.id, src_idx=i,
                dst=dst_id, dst_idx=i,
                tensor=out_tensor,
            ))

        g._rebuild_adjacency()

    def _rewire(self, g: OpGraph, src_id: str, comm_node: OpNode):
        """Insert comm_node between src_id and all its current successors.
        
        Args:
            g: OpGraph to modify
            src_id: ID of the source node
            comm_node: Communication node to insert
        """
        # Collect out-edges of src that we need to reroute
        old_out = [e for e in g.edges if e.src == src_id]

        # Remove those edges from the graph
        g.edges = [e for e in g.edges if e.src != src_id]

        # Add the comm node
        g.nodes[comm_node.id] = comm_node

        # src → comm (one edge per output slot of src)
        src_node = g.nodes[src_id]
        for i, out_tensor in enumerate(src_node.outputs):
            g.edges.append(Edge(
                src=src_id, src_idx=i,
                dst=comm_node.id, dst_idx=i,
                tensor=out_tensor,
            ))

        # comm → old successors
        for e in old_out:
            g.edges.append(Edge(
                src=comm_node.id, src_idx=e.src_idx,
                dst=e.dst, dst_idx=e.dst_idx,
                tensor=e.tensor,
            ))

        g._rebuild_adjacency()
