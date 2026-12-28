# metadata v1 → v2 對照表

每個案例的 `verification` 都歸零，`environment` 移到 `bugs/environment.json`，`randomness` 已移除，下表不重複列出。

| 案例 | 舊 target_api | 新 target_api | primary_category | tags | bug_type |
|---|---|---|---|---|---|
| torch_195451 | torch.slice_scatter / torch.compile | torch.slice_scatter<br>torch.compile | storage_aliasing | compilation | incorrect_state |
| torch_197893 | torch.compile / division by 1 | torch.Tensor.div<br>torch.compile | storage_aliasing | compilation | incorrect_state |
| torch_201590 | torch.cond / torch.Tensor.copy_ | torch.cond<br>torch.Tensor.copy_ | storage_aliasing | tensor_representation, aliasing, control_flow → **control_flow** | incorrect_state |
| torch_204033 | torch.Tensor.conj / torch.Tensor.imag / torch.compile | torch.Tensor.conj<br>torch.Tensor.imag<br>torch.compile | alias-replay/conjugate-imaginary-view → **storage_aliasing** | tensor_representation, conjugate_view, aliasing, storage, compile → **conjugate_view, compilation, alias_replay** | incorrect_state |
| torch_205157 | torch.Tensor.unfold / torch.compile / torch.Tensor.clone | torch.Tensor.unfold<br>torch.compile<br>torch.Tensor.clone | alias-replay/nested-unfold-view → **storage_aliasing** | tensor_representation, view, aliasing, unfold, storage → **view, unfold, alias_replay** | incorrect_state |
| torch_205682_1 | torch.cat / Tensor.split / torch.compile | torch.cat<br>torch.Tensor.split<br>torch.compile<br>torch.Tensor.add_ | storage_aliasing | tensor_layout, compilation | incorrect_state |
| torch_198155 | torch.compile / torch.softmax(int64) | torch.softmax<br>torch.compile | compilation | tensor_metadata | missing_exception |
| torch_203852 | torch.Tensor.index_add / float alpha on integer tensors | torch.Tensor.index_add | tensor_metadata |  | missing_exception |
| torch_197097 | torch.linalg.vector_norm / torch.compile | torch.linalg.vector_norm<br>torch.compile | compilation |  | unexpected_exception |
| torch_197399 | torch.Tensor.set_ storage rebind / torch.compile | torch.Tensor.set_<br>torch.compile | storage_aliasing | compilation, tensor_metadata | unexpected_exception |
| torch_198669 | torch.compile / torch.softmax / torch.eq | torch.softmax<br>torch.eq<br>torch.div<br>torch.compile | compilation |  | unexpected_exception |
| torch_199211 | torch.isin | torch.isin | tensor_layout |  | unexpected_exception |
| torch_199214 | torch.dequantize / torch.trunc_ / torch.compile | torch.dequantize<br>torch.Tensor.trunc_<br>torch.compile | compilation | storage_aliasing, materialization | unexpected_exception |
| torch_199350 | torch.view_as_complex_copy / torch.compile | torch.view_as_complex_copy<br>torch.nn.functional.adaptive_max_pool2d<br>torch.compile | tensor_layout | compilation | unexpected_exception |
| torch_199571 | torch.linalg.solve / torch.imag / torch.compile | torch.linalg.solve<br>torch.imag<br>torch.compile | tensor_metadata | compilation, materialization | unexpected_exception |
| torch_200017 | torch.autograd.functional.jacobian / torch.func.jacfwd | torch.autograd.functional.jacobian<br>torch.func.jacfwd | tangent-shape/matmul-vectorized-jacobian → **tensor_metadata** | tensor_representation, tangent_shape, vectorized_jacobian, matmul → **tangent_shape, vectorized_jacobian, matmul** | unexpected_exception |
| torch_202416 | torch.compile / torch.Tensor.detach | torch.compile<br>torch.Tensor.detach | tensor_metadata | tensor_layout, storage_aliasing | unexpected_exception |
| torch_202726 | torch.compile / __torch_function__ / Tensor.real | torch.Tensor.real<br>torch.Tensor.__torch_function__<br>torch.compile | tensor_metadata | compilation | unexpected_exception |
| torch_202862 | torch.ops.aten.unsqueeze_.default / torch.compile | torch.ops.aten.unsqueeze_.default<br>torch.compile | tensor_metadata | compilation | unexpected_exception |
| torch_203485 | torch.nn.functional.grouped_mm | torch.nn.functional.grouped_mm | tensor_layout | autograd | unexpected_exception |
| torch_203866 | DTensor / torch.save | torch.distributed.tensor.DTensor.from_local<br>torch.save | tensor_metadata | storage_aliasing, storage_offset, tensor_subclass | unexpected_exception |
| torch_205810 | torch.compile / torch.nn.Conv2d | torch.compile<br>torch.nn.Conv2d | tensor_metadata | tensor_representation, layout, autograd → **tensor_layout, autograd** | unexpected_exception |
| torch_197448 | torch.Tensor.expand / fill_ / torch.compile | torch.Tensor.expand<br>torch.Tensor.fill_<br>torch.compile | storage_aliasing | tensor_representation, expand, inplace → **expand, inplace** | wrong_forward_value |
| torch_198064 | torch.compile(dynamic=True) / SymInt.__round__ | torch.SymInt.__round__<br>torch.compile | tensor_metadata | compilation | silent_wrong_output → **wrong_forward_value** |
| torch_198071 | torch.compile / torch.clamp int8 out-of-range Python bounds | torch.clamp<br>torch.compile | tensor_metadata | compilation | silent_wrong_output → **wrong_forward_value** |
| torch_198095 | torch.compile / aliased input view | torch.compile | storage_aliasing | tensor_metadata, compilation | silent_wrong_output → **wrong_forward_value** |
| torch_198102 | Tensor.unfold / torch.compile | torch.Tensor.unfold<br>torch.compile | storage_aliasing | tensor_layout | silent_wrong_output → **wrong_forward_value** |
| torch_198118 | torch.linalg.pinv / TorchDispatchMode | torch.linalg.pinv<br>torch.utils._python_dispatch.TorchDispatchMode | tensor_metadata | materialization, autograd | silent_wrong_output → **wrong_forward_value** |
| torch_199020 | torch.cummax(out=...) | torch.cummax | storage_aliasing | tensor_representation, overlapping_storage, out → **overlapping_storage, out** | wrong_forward_value |
| torch_199229 | torch.Tensor.set_ / torch.compile | torch.Tensor.set_<br>torch.compile | storage_aliasing | tensor_representation, storage_aliasing, inplace → **inplace** | wrong_forward_value |
| torch_199644 | torch.compile / Tensor.item / unbacked float64 precision | torch.Tensor.item<br>torch.compile | tensor_metadata | compilation | silent_wrong_output → **wrong_forward_value** |
| torch_200599 | torch.linalg.lu_solve | torch.linalg.lu_solve | tensor_layout | singleton_batch_stride, cpu, silent_wrong_result → **singleton_batch_stride** | silent_wrong_result → **wrong_forward_value** |
| torch_200925 | torch.compile / AOTAutograd | torch.compile | storage_aliasing | tensor_representation, alias_storage_offset_cache → **alias_storage_offset_cache** | silent_wrong_output → **wrong_forward_value** |
| torch_201268 | torch.sparse_csr_tensor / torch.add.out | torch.add<br>torch.sparse_csr_tensor | tensor_layout | tensor_representation, sparse_csr_stride → **sparse_csr_stride** | silent_wrong_output → **wrong_forward_value** |
| torch_202482 | torch.cat / torch.nn.functional.linear / index_put | torch.cat<br>torch.nn.functional.linear<br>torch.Tensor.index_put_<br>torch.compile | storage_aliasing | compilation, tensor_layout | silent_wrong_output → **wrong_forward_value** |
| torch_202966_1 | torch.distributions.kl_divergence / Wishart | torch.distributions.kl_divergence<br>torch.distributions.Wishart | autograd | tensor_metadata, batch_reduction, wrong_forward_value → **tensor_metadata, batch_reduction** | wrong_forward_value |
| torch_203078 | torch.Tensor.scatter_add | torch.Tensor.scatter_add<br>torch.Tensor.scatter_reduce | tensor_layout | expanded_index, cpu, silent_wrong_result → **expanded_index** | silent_wrong_result → **wrong_forward_value** |
| torch_203806 | torch.compile / torch._foreach_copy_ / swapped tensor inputs | torch._foreach_copy_<br>torch.compile | storage_aliasing | optimizer_state, compilation | silent_wrong_output → **wrong_forward_value** |
| torch_204181 | torch.Tensor.fill_diagonal_ | torch.Tensor.fill_diagonal_ | tensor_layout | storage_aliasing | silent_wrong_output → **wrong_forward_value** |
| torch_204442 | torch.add / sparse CSR, CSC | torch.add | tensor_layout | tensor_representation, tensor_layout → **（空）** | silent_wrong_output → **wrong_forward_value** |
| torch_204446 | torch.Tensor.add_ / sparse COO | torch.Tensor.add_<br>torch.sparse_coo_tensor | storage_aliasing |  | silent_wrong_output → **wrong_forward_value** |
| torch_205404 | torch.compile / Tensor.add_ / StorageOverlapPartition | torch.compile<br>torch.Tensor.add_ | aliasing/partial-overlap-cache → **storage_aliasing** | tensor_representation, aliasing, partial-overlap-cache → **partial_overlap_cache** | wrong_forward_value |
| torch_205616 | torch.amax | torch.amax | storage_aliasing | tensor_metadata | silent_wrong_output → **wrong_forward_value** |
| torch_205620 | torch.linalg.solve_triangular | torch.linalg.solve_triangular | storage_aliasing | tensor_layout | silent_wrong_output → **wrong_forward_value** |
| torch_206126 | torch.linalg.lu_solve | torch.linalg.lu_solve | storage_aliasing | tensor_layout, storage_aliasing → **tensor_layout** | silent_wrong_output → **wrong_forward_value** |
| torch_197888 | aten.adaptive_max_pool3d_backward / F.adaptive_max_pool3d | torch.ops.aten.adaptive_max_pool3d_backward<br>torch.nn.functional.adaptive_max_pool3d | tensor_layout | stride, noncontiguous_indices, channels_last_3d, autograd | silent_wrong_gradient → **wrong_gradient** |
| torch_200572 | torch.compile / torch.autograd.Function / view | torch.autograd.Function<br>torch.Tensor.unsqueeze<br>torch.compile | graph_lifecycle | autograd, compilation | silent_wrong_gradient → **wrong_gradient** |
| torch_201649 | torch.compiler.nested_compile_region / saved buffers | torch.compiler.nested_compile_region<br>torch.compile | graph_lifecycle | autograd, storage_aliasing | silent_wrong_gradient → **wrong_gradient** |
| torch_202364 | torch.compile / as_strided_ | torch.Tensor.as_strided_<br>torch.compile | autograd | tensor_representation, view_stride_autograd → **view_stride_autograd** | silent_wrong_gradient → **wrong_gradient** |
| torch_202966_2 | torch.distributions.kl_divergence / Wishart | torch.distributions.kl_divergence<br>torch.distributions.Wishart<br>torch.autograd.grad | autograd | training_state, gradient_disconnection, wrong_gradient → **gradient_disconnection** | silent_wrong_gradient → **wrong_gradient** |
| torch_204407 | torch.linalg.slogdet | torch.linalg.slogdet<br>torch.Tensor.conj<br>torch.Tensor.imag | autograd | tensor_layout, complex, conjugate_view | silent_wrong_gradient → **wrong_gradient** |
| torch_204426 | torch.compile / torch.no_grad / Tensor view | torch.compile<br>torch.no_grad<br>torch.Tensor.view | autograd | tensor_layout, storage_aliasing | silent_wrong_gradient → **wrong_gradient** |
| torch_205112 | torch.func.jacrev / torch.cdist | torch.func.jacrev<br>torch.cdist | autograd | graph_lifecycle | silent_wrong_gradient → **wrong_gradient** |
| torch_192639 | torch.autograd.forward_ad / dispatch_functionalize | torch.autograd.forward_ad.unpack_dual<br>torch._subclasses.functional_tensor.dispatch_functionalize | autograd | tensor_metadata | wrong_metadata |
| torch_198056 | torch.compile / NumPy cumsum(int8) | numpy.cumsum<br>torch.compile | compilation | tensor_metadata | silent_wrong_output → **wrong_metadata** |
| torch_198081 | torch.compile / torch.any uint8 dtype | torch.any<br>torch.compile | tensor_metadata | compilation | incorrect_state → **wrong_metadata** |
| torch_198851 | torch.any / torch.all with dim=() | torch.any<br>torch.all<br>torch.compile | compilation |  | silent_wrong_output → **wrong_metadata** |
| torch_198852 | torch.compile / torch.cat empty higher-precision tensor | torch.cat<br>torch.compile | tensor_metadata | compilation | incorrect_state → **wrong_metadata** |
| torch_198868 | torch.compile / scalar scatter with empty index | torch.scatter<br>torch.compile | tensor_metadata | compilation | incorrect_state → **wrong_metadata** |
| torch_198994 | torch.compile / F.soft_margin_loss mixed input-target dtype | torch.nn.functional.soft_margin_loss<br>torch.compile | tensor_metadata | compilation | incorrect_state → **wrong_metadata** |
| torch_199920 | aten._fused_moving_avg_obs_fq_helper_functional / FakeTensorMode | torch.ops.aten._fused_moving_avg_obs_fq_helper_functional<br>torch._subclasses.fake_tensor.FakeTensorMode | tensor_metadata | compilation | incorrect_state → **wrong_metadata** |
| torch_205682_2 | torch.cat / Tensor.split / torch.compile | torch.cat<br>torch.Tensor.split<br>torch.compile | tensor_metadata | dtype_promotion, compilation | wrong_metadata |
| torch_205497 | torch.optim.SGD | torch.optim.SGD | optimizer_state | tensor_layout | incorrect_state → **wrong_optimizer_update** |
| torch_192202_1 | get_optimizer_state_dict | torch.distributed.checkpoint.state_dict.get_optimizer_state_dict | checkpoint/partial-optimizer-state → **optimizer_state** | training_state, checkpoint, partial-optimizer-state → **checkpointing, partial_optimizer_state** | incorrect_state |
| torch_192202_2 | set_optimizer_state_dict | torch.distributed.checkpoint.state_dict.set_optimizer_state_dict | checkpoint/frozen-optimizer-state → **optimizer_state** | training_state, checkpoint, frozen-optimizer-state → **checkpointing, frozen_optimizer_state** | incorrect_state |
| torch_195488 | torch.amp.autocast / torch.compile | torch.amp.autocast<br>torch.compile | graph_lifecycle | training_state, graph_lifecycle → **（空）** | incorrect_state |
| torch_198624 | torch.Tensor.detach / add_ / torch.compile | torch.Tensor.detach<br>torch.Tensor.add_<br>torch.compile | autograd/detach-alias-history → **autograd** | training_state, autograd, detach-alias-history → **detach_alias_history** | incorrect_state |
| torch_199151 | torch.ao.quantization.observer.PerChannelMinMaxObserver | torch.ao.quantization.observer.PerChannelMinMaxObserver | tensor_metadata | training_state, tensor_metadata → **（空）** | incorrect_state |
| torch_201158 | torch.utils.checkpoint.create_selective_checkpoint_contexts | torch.utils.checkpoint.create_selective_checkpoint_contexts | checkpointing | training_state, checkpointing → **（空）** | incorrect_state |
| torch_201615 | torch.optim.SGD / torch.amp.GradScaler | torch.optim.SGD<br>torch.amp.GradScaler | optimizer_state | training_state, optimizer_state, amp → **amp** | incorrect_state |
| torch_201669 | torch.optim.SGD.load_state_dict | torch.optim.SGD.load_state_dict | optimizer_state | training_state, optimizer_state, dtype → **dtype** | incorrect_state |
| torch_202706 | torch.autocast | torch.autocast | graph_lifecycle | training_state, autocast, context_state → **autocast, context_state** | incorrect_state |
| torch_203921 | torch.optim.swa_utils.AveragedModel | torch.optim.swa_utils.AveragedModel | optim/ema-discrete-buffer → **other** | training_state, optim, ema-discrete-buffer → **ema_discrete_buffer** | incorrect_state |
| torch_204269 | torch.nn.utils.clip_grad_norm_ / get_total_norm | torch.nn.utils.clip_grad_norm_<br>torch.nn.utils.get_total_norm | optimizer_state | autograd, training_state → **autograd** | incorrect_state |
| torch_204339 | torch.compile / torch._dynamo.graph_break / torch.optim.Adam | torch.optim.Adam<br>torch._dynamo.graph_break<br>torch.compile | graph_lifecycle | training_state, optimizer_ownership, tensor_lifetime → **optimizer_ownership, tensor_lifetime** | incorrect_state |
| torch_204775 | torch.nn.BatchNorm1d / num_batches_tracked | torch.nn.BatchNorm1d | batchnorm/empty-batch-running-state → **other** | training_state, batchnorm, buffer-state, running-statistics → **batchnorm, buffer_state, running_statistics** | incorrect_state |
| torch_197887 | torch.compile / torch.matmul | torch.matmul<br>torch.compile | tensor_metadata | storage_aliasing, compilation, autograd | silent_wrong_gradient → **missing_exception** |
| torch_200524 | torch.compile / torch.full(fill_tensor_requires_grad) | torch.full<br>torch.compile | autograd | compilation | missing_exception |
| torch_202806 | torch.compile / Tensor.detach | torch.Tensor.detach<br>torch.compile | storage_aliasing | tensor_metadata, autograd, compilation | silent_wrong_gradient → **missing_exception** |
| torch_205134 | torch.Tensor.apply_ | torch.Tensor.apply_<br>torch.Tensor.detach | tensor_metadata | storage_aliasing, autograd, version_counter | silent_wrong_gradient → **missing_exception** |
| torch_197092 | torch._dynamo.compiled_autograd / F.interpolate | torch.nn.functional.interpolate<br>torch._dynamo.compiled_autograd._enable<br>torch.compile | compilation | autograd | unexpected_exception |
| torch_199215 | torch.compile / freezing_discard_parameters | torch.nn.Parameter<br>torch.compile | compilation | optimizer_state | unexpected_exception |
| torch_199258 | torch.utils.checkpoint.checkpoint(use_reentrant=False) / torch.compile | torch.utils.checkpoint.checkpoint<br>torch.compile | checkpointing | graph_lifecycle, compilation | unexpected_exception |
| torch_199941 | torch.vander / torch.linalg.vander | torch.vander<br>torch.linalg.vander | autograd |  | unexpected_exception |
| torch_203487 | torch.distributed.fsdp.fully_shard / get_optimizer_state_dict | torch.distributed.fsdp.fully_shard<br>torch.distributed.checkpoint.state_dict.get_optimizer_state_dict | fsdp2/optimizer-state-lifecycle → **optimizer_state** | training_state, fsdp2, optimizer_state, no_grad → **fsdp2, no_grad** | unexpected_exception |
| torch_204544 | torch.compile / Tensor.backward(retain_graph=True) | torch.compile<br>torch.Tensor.backward | graph_lifecycle | training_state, graph_lifecycle → **（空）** | unexpected_exception |
| torch_198119 | torch.nn.functional.avg_pool1d | torch.nn.functional.avg_pool1d<br>torch.compile | compilation | autograd | silent_wrong_gradient → **wrong_gradient** |
| torch_200600 | torch.linalg.solve / forward over reverse AD | torch.linalg.solve<br>torch.autograd.forward_ad | autograd | graph_lifecycle | silent_wrong_gradient → **wrong_gradient** |
| torch_201089 | torch.compile / buffer mutation | torch.compile | graph_lifecycle | training_state, forward_buffer_mutation_backward → **forward_buffer_mutation_backward** | silent_wrong_gradient → **wrong_gradient** |
| torch_201633 | torch.segment_reduce | torch.segment_reduce | autograd |  | silent_wrong_gradient → **wrong_gradient** |
| torch_201947 | torch.asinh / torch.acosh float16 backward | torch.asinh<br>torch.acosh | autograd |  | silent_wrong_gradient → **wrong_gradient** |
| torch_201970 | torch.compile / FX graph cache / retain_graph | torch.compile<br>torch.Tensor.backward | graph_lifecycle | autograd, compilation | silent_wrong_gradient → **wrong_gradient** |
| torch_202956 | torch.func.jvp / torch.func.vjp / torch.nn.functional.embedding | torch.func.jvp<br>torch.func.vjp<br>torch.nn.functional.embedding | autograd/embedding-padding-forward-ad → **autograd** | training_state, forward_ad, padding_idx, jvp-vjp → **forward_ad, padding_idx, jvp_vjp** | wrong_gradient |
| torch_202965 | torch.distributions.kl_divergence | torch.distributions.kl_divergence<br>torch.distributions.Categorical | autograd |  | silent_wrong_gradient → **wrong_gradient** |
| torch_203946 | torch.nn.functional.cosine_similarity | torch.nn.functional.cosine_similarity | autograd |  | silent_wrong_gradient → **wrong_gradient** |
| torch_204024 | torch.linalg.det / torch.autograd.forward_ad | torch.linalg.det<br>torch.autograd.forward_ad | autograd/singular-determinant-jvp → **autograd** | training_state, forward_ad, determinant, singular_matrix → **forward_ad, determinant, singular_matrix** | wrong_gradient |
| torch_204478 | F.layer_norm / torch.autograd.grad | torch.nn.functional.layer_norm<br>torch.autograd.grad | autograd | autograd, training_state → **（空）** | silent_wrong_gradient → **wrong_gradient** |
| torch_204825 | torch.compile / custom autograd.Function | torch.autograd.Function<br>torch.autograd.grad<br>torch.compile | graph_lifecycle | autograd, compilation | silent_wrong_gradient → **wrong_gradient** |
| torch_205653 | torch.hypot | torch.hypot | autograd |  | silent_wrong_gradient → **wrong_gradient** |
| torch_205654 | torch.special.log_ndtr | torch.special.log_ndtr | autograd |  | silent_wrong_gradient → **wrong_gradient** |
| torch_204188 | torch.distributed.checkpoint | torch.distributed.checkpoint.save<br>torch.distributed.checkpoint.DefaultSavePlanner | graph_lifecycle | training_state, checkpoint_metadata_cache → **checkpoint_metadata_cache** | incorrect_state → **wrong_metadata** |
