"""Forward, loss and backward of a training step, captured once as a CUDA graph.

A CUDA graph is a recording of GPU work. While a stream is *capturing*, kernel
launches, memcpys and NCCL collectives issued to it are not executed; they are
appended to a graph instead, with their arguments — pointers included — frozen
as they were at capture time. ``graph.replay()`` then submits the whole thing
with one ``cudaGraphLaunch``: no Python, no autograd, no dispatcher, no
per-kernel launch call.

Everything below follows from "the pointers are frozen":

* **Static inputs.** The graph reads ``input_ids`` and ``labels`` from the
  addresses it saw at capture. A new batch has to be *copied into* those
  tensors, never rebound.
* **Static outputs.** The loss, the aux losses logged by the routers, and every
  ``param.grad`` live wherever the capture allocated them, in the graph's
  private memory pool. Each replay overwrites them in place. Holding a reference
  to them is how they are read; letting autograd reset ``.grad`` to ``None``
  would orphan the tensor the graph keeps writing.
* **Static shapes and control flow.** Python runs once, at capture. A shape
  derived from the data, a ``.item()``, or a branch on a GPU value would either
  fail to capture (a sync is illegal mid-capture) or be baked in forever. The
  MoE layer qualifies only with grouped GEMM, which keeps the per-expert counts
  on the device, and a dispatcher whose shapes do not depend on the routing:
  the all-gather one with compiled routing (``num_tokens * topk`` rows), or
  the all-to-all one with drop-and-pad (``capacity`` rows per expert, which
  also fixes every split size of its collectives).
* **State read by kernels must be updated in place.** The aux-loss scale that
  :class:`~model.moe.moe_utils.MoEAuxLossAutoScaler` multiplies by in backward
  is one such tensor: the trainer allocates it once and never replaces it.

Context parallelism fits these rules without changes to the graph itself:

* The zigzag split runs in the trainer, before the batch is copied into the
  static inputs, so the graph only ever sees ``(B, S/cp)`` tokens.
* The RoPE rows at the zigzag positions, the ``all_gather`` mask and the
  ring's local causal mask are cached when first built, which happens in
  the warmup steps; the capture reads the cached tensors.
* The ring's ``batch_isend_irecv`` and the ``all_gather`` collectives are
  NCCL work like any other: they run on NCCL's stream, and ``wait()`` only
  makes the capturing stream wait for them, which the capture records as a
  dependency. The warmup steps make the first ring hop, which is where NCCL
  sets up its point-to-point connections. Doing that mid-capture would fail.

Packed sequences add three per-step inputs and one per-step reduction:

* ``position_ids`` and the fixed-width ``cu_seqlens`` are static inputs like
  ``input_ids`` and ``labels``. The dataset pads every row's ``cu_seqlens``
  to the same width with zero-length documents, so the copy always fits.
* :class:`~model.packed_seq_params.PackedSeqParams` is built *inside* the
  step from those buffers, so every table derived from the boundaries (the
  varlen boundaries, the all-gather mask, the ring's half indices) is
  recomputed by the graph on every replay, from that step's batch. All of
  them are ``searchsorted``, ``gather`` and ``arange`` with static shapes,
  and ``max_seqlen`` is a Python int: nothing reads a value on the host.
* The target count's all-reduce over DP x CP is issued inside the step
  too, from the static labels: the capture records it like any other NCCL
  collective, and the replay overlaps it with the forward as the eager step
  does.

What stays outside the graph is everything that changes between steps in ways
a frozen recording cannot follow: the learning rate (a Python float), the data
loader, the gradient all-reduce across data-parallel ranks, clipping and the
optimizer. Those still launch eagerly after each replay.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from model.moe.moe_utils import collect_aux_losses_for_logging, save_aux_loss_for_logging
from model.nvtx import nvtx_range


class GraphedForwardBackward:
    """Run ``warmup_steps`` eager steps, capture the next, replay all later ones.

    ``step(*inputs)`` runs the forward and the loss and returns
    ``(loss, *outputs)``; the wrapper adds autocast and the backward. Call the
    wrapper once per training step with that step's input tensors (always
    the same shapes); it returns ``(loss, *outputs)``, which once captured
    are the graph's static outputs, overwritten by every replay. The
    gradients are left in ``param.grad`` exactly as ``loss.backward()`` would
    leave them, so whatever runs after (gradient sync, clipping, optimizer)
    is unchanged.
    """

    def __init__(
        self,
        step: Callable[..., tuple[torch.Tensor, ...]],
        *,
        amp_dtype: torch.dtype,
        amp_enabled: bool,
        warmup_steps: int,
    ) -> None:
        self.step = step
        self.amp_dtype = amp_dtype
        self.amp_enabled = amp_enabled
        self.warmup_steps = warmup_steps
        self.graph: torch.cuda.CUDAGraph | None = None
        self._eager_steps_done = 0
        self._side_stream = torch.cuda.Stream()
        self.static_inputs: tuple[torch.Tensor, ...] = ()
        self.static_outputs: tuple[torch.Tensor, ...] = ()
        self._static_aux_losses: list[torch.Tensor] = []

    @property
    def captured(self) -> bool:
        return self.graph is not None

    def _forward_backward(self, *inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        # cache_enabled=False: autocast's weight-cast cache is freed when the
        # context exits, which would leave the graph reading freed memory. It is
        # also off for the warmup steps so torch.compile's guards see the same
        # autocast state at capture as when it compiled, and do not recompile
        # in the middle of a capture.
        with torch.amp.autocast(
            device_type="cuda", dtype=self.amp_dtype, enabled=self.amp_enabled,
            cache_enabled=False,
        ):
            outputs = tuple(self.step(*inputs))
        outputs[0].backward()
        return outputs

    def __call__(self, *inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if self.graph is not None:
            return self._replay(inputs)
        if self._eager_steps_done < self.warmup_steps:
            self._eager_steps_done += 1
            return self._warmup(inputs)
        self._capture(inputs)
        return self._replay(inputs)

    def _warmup(self, inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        """An ordinary eager step, on the side stream the PyTorch docs prescribe.

        These steps are what makes capture possible at all: they compile the
        torch.compile'd regions and both Triton segment-sum kernels, pick the
        cuBLAS algorithms, and create the NCCL communicators. Each of those does
        something on its first call (a sync, a host-side allocation, a
        benchmark run) that is illegal inside a capture.
        """
        stream = self._side_stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), nvtx_range("graph-warmup"):
            outputs = self._forward_backward(*inputs)
        torch.cuda.current_stream().wait_stream(stream)
        return outputs

    def _capture(self, inputs: tuple[torch.Tensor, ...]) -> None:
        self.static_inputs = tuple(t.clone() for t in inputs)
        # The caller has just reset every .grad to None (or, for impls whose
        # buckets own the gradients, zeroed the buckets in place). In the first
        # case AccumulateGrad allocates each gradient inside the capture, so the
        # gradients become graph outputs that every replay overwrites; in the
        # second the graph accumulates into the bucket views, which the caller
        # keeps zeroing between replays.
        self.graph = torch.cuda.CUDAGraph()
        with nvtx_range("graph-capture"), torch.cuda.graph(self.graph):
            self.static_outputs = self._forward_backward(*self.static_inputs)
        # The routers appended their aux losses while being captured. Those
        # tensors are graph outputs too: keep them and re-log them after every
        # replay, when they hold that replay's values.
        self._static_aux_losses = collect_aux_losses_for_logging()

    def _replay(self, inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        with nvtx_range("graph-replay"):
            for static, new in zip(self.static_inputs, inputs, strict=True):
                static.copy_(new)
            self.graph.replay()
        for aux_loss in self._static_aux_losses:
            save_aux_loss_for_logging(aux_loss)
        return self.static_outputs
