# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CoreX workarounds for SGLang 0.5.18 prefill logits and EAGLE graph capture."""

import sys
import time
from functools import wraps


def _wrap_prune(original, extend_mode):
    import torch

    @wraps(original)
    def prune(
        self,
        hidden_states,
        hidden_states_before_norm,
        aux_hidden_states,
        logits_metadata,
    ):
        lengths = logits_metadata.extend_seq_lens_cpu
        if (
            logits_metadata.forward_mode == extend_mode
            and not logits_metadata.extend_return_logprob
            and lengths is not None
            and len(lengths) == 1
            and lengths[0] > 0
            and lengths[0] == hidden_states.shape[0]
            and not torch.cuda.is_current_stream_capturing()
        ):
            # An unpadded single prompt ends at the last physical row. Avoid
            # the intermittent invalid CoreX device index from cumsum(lens)-1.
            before_norm = (
                None
                if hidden_states_before_norm is None
                else hidden_states_before_norm[-1:]
            )
            if isinstance(aux_hidden_states, torch.Tensor):
                aux_hidden_states = aux_hidden_states[-1:]
            elif aux_hidden_states is not None:
                aux_hidden_states = [hidden[-1:] for hidden in aux_hidden_states]
            return hidden_states[-1:], before_norm, aux_hidden_states, None, None, []
        return original(
            self,
            hidden_states,
            hidden_states_before_norm,
            aux_hidden_states,
            logits_metadata,
        )

    return prune


def _capture_triton_graphs(worker, eagle):
    """Use the upstream runners directly for this known graph-capable backend."""
    worker.cuda_graph_runner = None
    worker.cuda_graph_runner_for_draft_extend = None
    if eagle.check_cuda_graph_backend(eagle.Phase.DECODE, eagle.Backend.DISABLED):
        return
    if eagle.get_model().model_impl == "mindspore":
        return

    capture_bs, _ = eagle.get_batch_sizes_to_capture(worker.draft_runner)
    backend = eagle.get_exec().graph.cuda_graph_config.decode.backend

    def capture(phase, tokens_per_request, runner):
        start = time.perf_counter()
        before = eagle.get_available_gpu_memory(worker.device, worker.gpu_id)
        name = phase.replace("_", " ")
        eagle.log_info_on_rank0(
            eagle.logger,
            f"Capture {name} CUDA graph begin. backend={backend}, "
            f"num_tokens_per_req={tokens_per_request}, bs={capture_bs}, "
            f"avail mem={before:.2f} GB",
        )
        graph = runner(worker)
        used = before - eagle.get_available_gpu_memory(worker.device, worker.gpu_id)
        elapsed = time.perf_counter() - start
        memory = worker._specialized_graph_memory_usage
        timing = worker._specialized_graph_time_usage
        memory[phase] = memory.get(phase, 0.0) + used
        timing[phase] = timing.get(phase, 0.0) + elapsed
        eagle.log_info_on_rank0(
            eagle.logger,
            f"Capture {name} CUDA graph end. elapsed={elapsed:.2f} s, mem usage={used:.2f} GB",
        )
        return graph

    if worker.speculative_num_steps > 1:
        worker.cuda_graph_runner = capture(
            "draft_decode", worker.topk, eagle.EAGLEDraftCudaGraphRunner
        )
    if not eagle.envs.SGLANG_DISABLE_DRAFT_EXTEND_CUDA_GRAPH.get():
        worker.cuda_graph_runner_for_draft_extend = capture(
            "draft_extend",
            worker.speculative_num_draft_tokens,
            eagle.EAGLEDraftExtendCudaGraphRunner,
        )


def _patch_draft_worker(eagle):
    original = eagle.EagleDraftWorker._capture_cuda_graphs
    if getattr(original, "_iluvatar_triton_graph", False):
        return

    @wraps(original)
    def capture(worker):
        if worker.target_worker.device == "cuda" and isinstance(
            worker.draft_extend_attn_backend, eagle.TritonAttnBackend
        ):
            return _capture_triton_graphs(worker, eagle)
        return original(worker)

    capture._iluvatar_triton_graph = True
    eagle.EagleDraftWorker._capture_cuda_graphs = capture


def patch_mtp():
    from sglang.srt.layers.logits_processor import LogitsProcessor
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    original = SpeculativeAlgorithm.create_worker
    if getattr(original, "_iluvatar_mtp", False):
        return

    @wraps(original)
    def create_worker(self, server_args):
        worker_cls = original(self, server_args)
        # SGLang imports speculative workers lazily. Patch the returned EAGLE
        # class before construction, without importing it for other algorithms.
        if (
            worker_cls is not None
            and worker_cls.__module__ == "sglang.srt.speculative.eagle_worker_v2"
        ):
            _patch_draft_worker(sys.modules[worker_cls.__module__])
        return worker_cls

    create_worker._iluvatar_mtp = True
    LogitsProcessor._get_pruned_states = _wrap_prune(
        LogitsProcessor._get_pruned_states, ForwardMode.EXTEND
    )
    SpeculativeAlgorithm.create_worker = create_worker
