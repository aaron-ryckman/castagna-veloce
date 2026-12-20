# DeepSeek-V4.1 candidate mask

For each query, layer 20 ranks blocks of eight compressed KV rows by their best causally visible indexer score. It keeps 2,048 blocks, always including the newest visible block, even when partial. Layer 20 still ranks its own rows without the block mask. Layers 24, 28, 32 and 36 add a shared bias (zero inside the selected blocks, negative infinity elsewhere) before selecting their own top 512 rows. Intervening layers reuse the preceding row selection.

Layer 20 stores one row per token. The first query that can discard a block is token 16,385 (2,048 x 8 x 1 + 1). A batch with at most 16,384 visible rows adds no candidate operations, regardless of cache padding. If any of the three candidate keys is absent, the original graph runs at every length.

Tensor parallelism splits attention heads. The indexer, compressed cache and block mask are mirrored within each TP group, so each rank sees the same row indices. The split below starts the second group at layer 20 and keeps its shared cache with its readers.

## MI50 perplexity comparison

Use a Release HIP build. Set `MODEL` to the first shard of the Castagna 1214 GGUF without candidate keys and `CORPUS` to a local text file with at least 65,536 model tokens. Run sequentially in Bash on the eight cards.

```bash
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 LLAMA_TP_GROUP=4 LLAMA_TP_LAYER_SPLIT=20,21
args=(--offline -m "$MODEL" -f "$CORPUS" -sm tensor -ngl 999 -fa on -c 32768 -b 512 -ub 128 --chunks 1 -lv 4)
key=deepseek41.attention.indexer
./build/bin/llama-perplexity "${args[@]}"
./build/bin/llama-perplexity "${args[@]}" --override-kv "$key.candidate_source_layer=int:20,$key.candidate_top_k_blocks=int:2048,$key.candidate_block_size=int:8"
```

Check that the second run logs all three metadata overrides. Compare the two finite final PPL estimates on the same chunk. Scoring starts in the second half, above the threshold. CPU checks used synthetic weights. HIP execution, memory use, speed and long-context quality with the released weights remain unverified.

## Known issue

Candidate selection relies on a deterministic top-k. The default MI50 kernel (row radix) breaks ties by index, so
every tensor-parallel rank picks the same blocks. With `GGML_CUDA_TOPK_ROW=0` the older fallback resolves ties at the
cutoff by atomic arrival order, so ranks can pick different blocks and later layers can attend to different rows on
different devices. Do not set `GGML_CUDA_TOPK_ROW=0` with this model, or give that fallback an index tie-break first.
