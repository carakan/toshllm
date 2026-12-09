# The AMD Metal port on current upstream — state, measurements and what a ship needs

Branch `port/amd-metal-tahoe`, written 2026-12-06. Every number below was measured on
this machine with the binaries named in the command.

## The machine

| | |
|---|---|
| host | Intel Core i9-10900 (Mac Pro), x86_64, macOS 26.7.3 (Tahoe), Darwin 25.6.0 |
| GPU | AMD Radeon RX 6800 XT, 16 GB, Metal 3 (`MTLGPUFamilyMetal3`), exposed as `MTL0` |
| engine arch | x86_64 Mach-O, single slice (the build script's `ARCH` defaults to `uname -m`) |
| Metal | Apple's Metal 3 shim over the AMD driver: 32-lane SIMD groups, **no** SIMD-group matrix unit, `has_bfloat = true` but no bfloat arithmetic |

Two facts drive every AMD-specific decision in the port: the card has **no matrix unit**
(so the matmul runs the port's manual GEMM) and Metal's bfloat **type exists but cannot
be computed** (so bf16 weights go through the port's hand-written `bf16e` widening).

## What the branch is

The image engine takes upstream stable-diffusion.cpp master whole and carries the AMD
Metal backend as a patch series on top of it.

| pin | value |
|---|---|
| `SD_COMMIT` | `da1c031` — stable-diffusion.cpp master (1202 commits, 97 ahead of the previous port) |
| `GGML_COMMIT` | `5db9ef67` — the ggml commit master's own submodule points at (leejet/ggml, branch `sd.cpp`) |
| llama.cpp / whisper.cpp | unchanged (`b1b770d` / `371b5a7`) |

The ggml Metal backend has not changed between `eeda9ec` (the previous port's ggml) and
`5db9ef67`: four commits in between, none of them in `ggml/src/ggml-metal`. The AMD
kernels therefore carried over unchanged; only the *engine* side had to be redone.

Patch layout:

| series | applied from | content |
|---|---|---|
| `patches/image-metal/0001-ggml-core-and-ops.patch` | `vendor/stable-diffusion.cpp/ggml` | the ggml-level types and ops the backend needs |
| `patches/image-metal/0002-metal-kernels.patch` | same | `ggml/src/ggml-metal/kernels/` — the AMD kernels in upstream's split layout |
| `patches/image-metal/0003-metal-host.patch` | same | `ggml/src/ggml-metal/*.cpp\|.m\|.h` — host side, dispatch, function constants |
| `patches/image/0050,0051,0053,0057,0059,0060,0061,0073,0074,0075,0077` | engine root | the engine-side features and fixes, re-cut against master |

The engine builds beside the stable one, so both can be compared. `SD_BUILD_DIR` is the
convention for the port branch: **`next` means the testing build, in its own directory, and
never mixes with the stable `fork/main` build.** The Qwen-Image gate (`test-qwen-image.sh`)
and the app bundle (`make-app.sh`) read the same variable, so the gate and the shipped app
always carry the engine the build produced:

```sh
SD_BUILD_DIR=build-static-next ./scripts/build-engines.sh   # port engine + gate + bundle
#   stable engine: vendor/stable-diffusion.cpp/build-static/bin/sd-cli
#   ported engine: vendor/stable-diffusion.cpp/build-static-next/bin/sd-cli
```

The ported engine loads its kernels from `build-static-next/bin/kernels/*.metallib` (43
libraries) and not from a single `default.metallib`: that is upstream's split layout.

## What had to change against master

Master replaced the procedural pipeline (`src/pipeline/diffusion_engine.cpp`,
`src/pipeline/image.cpp`, `src/pipeline/video.cpp`, the class `StableDiffusionGGML`) with
the DGL template architecture (`src/dgl/`, `src/api/templates/*.dgl`). Three of the
engine-side patches had no home left and were retired:

| retired | why |
|---|---|
| `0049` free the diffusion weights before the decode | its call site was `src/pipeline/image.cpp`; the templates have no such hook. The weight store now unregisters a component's tensors under the residency manager (`ModelManager::unregister_param_tensors`), which is the mechanism the patch wanted |
| `0052` promote bf16 weights on a device without bfloat | its hook was `StableDiffusionGGML::init`, a class master no longer has. This device reports `has bfloat = true` and the promotion never ran here |
| `0076` oversubscribe the last resort | master's capacity check now continues with the backend allocation when the budget allows it, which is what the patch did by hand |

Four more were re-cut against master's code: `0050` (the VAE tile yield moved to
`report_tile_progress`), `0051` (the loader's `pread` path), `0075` (the one-token prompt
guard moved to `src/conditioning/llm_conditioner.cpp`), `0077` (the INT8 scalar-dot kernel
for a device with no matrix unit, re-anchored on the current `src/core/metal/int8.mm`).

## The bug this port found

The AMD port's transpose copy (`kernel_cpy_transpose_f32`, in `0003`) tiles a strided
f32 view through threadgroup memory. Its gate only asked for a contiguous destination and
a source whose dim-0 stride is larger than its dim-1 stride — which a *contiguous* source
also satisfies. The kernel walks the destination with the **source's** logical shape, so
when the destination had other dimensions (a copy that reshapes, as the flux2/MOSS model
does) it wrote the elements by (i0, i1) instead of linearly: the render came out as noise.

The fix is one line in the gate — the two shapes have to agree:

```c
ne0 == ne00 && ne1 == ne01 && ne2 == ne02 && ne3 == ne03 &&
```

The symptom was MOSS-Image SFT rendering pure noise on the GPU while the same engine on
the CPU rendered a correct image, and it disappeared with `TOSH_CPY_TRANSPOSE_DISABLE=1`.
The gate now rejects the reshape, and the general copy path handles it.

## Taking a llama.cpp patch into the image engine

The two engines carry the **same** AMD Metal work: `patches/llama/metal/*` and
`patches/image-metal/*` are two cuts of one backend, so the llama side is not a source
of features the image engine never got. Comparing the identifiers every llama patch
introduces against the image engine's whole ggml, 16 of the 46 llama patches that touch
`ggml-metal` have something the image tree does not have. Ten of those are LLM machinery
an image engine has no use for (Dynamic MoE with its host cache, expert prefetch,
multi-GPU events and allreduce, Inkling2, dflash, the 8-bit recurrent state, the turbo KV
and WHT caches). The rest are the portable ones:

| llama patch | what the image engine lacks | what it takes |
|---|---|---|
| `0082` (PR #173) the wave64 mul_mat allowlist | the type gate that keeps a wave64 card from building a pipeline that does not exist | ported here, see below |
| `0079` the mxfp4 value table on AMD | the image tree's wave32 mxfp4 mat-vec kept the value table in a threadgroup memory the host never reserved, so the table was written outside the buffer and the mat-vec returned `inf` on this card (the 20 `mxfp4` failures of the backend suite) | ported here: the host reserves the memory for the table, see below |
| `0087` the discrete-GPU query | an exported backend proc the app uses for its live-VRAM report | the image engine picks its device itself, so it has no user |
| `0007` the wave64 mul_mat_id kernel | the batched wave64 mat-mat with ids | only MoE runs `mul_mat_id`; the image tree has the wave64 mat-vec ids kernel, so the port refuses the op instead of aborting on a missing pipeline |

The method for a portable patch, worked out on `0082`:

1. **Apply it in the image tree.** llama's patches are cut from the llama.cpp root and
   the image series from the ggml root, so inside `vendor/stable-diffusion.cpp/ggml` it
   is `git apply --reject -p2 patches/llama/metal/<patch>`. The hunks that land are the
   ones whose context the two trees still share.
2. **Re-anchor the hunks that do not.** The image tree's host side is split the way the
   port needs it (`ggml-metal-device.cpp` holds upstream's host code, `ggml-metal-device.m`
   the AMD additions), and its `mul_mv` kernels are a port of the same kernels, so the
   context differs even where the logic does not.
3. **Regenerate the series from the resolved tree and prove the round trip.** Commit the
   tree, cut the three patches against the pinned ggml commit (`5db9ef67`), then reset to
   the pin, apply the three patches and require the tree to come back byte-identical.
   The cut must leave out the two engine-side patches that also touch
   `ggml/src/ggml-metal` (the null check and the flash attention guards): the build
   applies them after this series, so a cut that carries them applies them twice.
4. **Build and test.** `SD_BUILD_DIR=build-static-next SKIP_LLAMA=1 SKIP_WHISPER=1
   ./scripts/build-engines.sh`, then `test-backend-ops -b MTL0 -o MUL_MAT` and
   `-o MUL_MAT_ID` on the ported ggml, then the two renders.

### PR #173 in the image engine

llama's `0082` adds `ggml_metal_supports_wave64_mul_mat_type` and
`ggml_metal_supports_wave64_mul_mat_op` and routes the wave64 `mul_mat` and
`mul_mat_id` paths through them, so a wave64 card (Polaris, Vega) refuses a type it has
no kernel for instead of claiming support for it and aborting when the pipeline does not
exist. The image engine has the same wave64 kernels, so a user on one of those cards
rendering an image would hit the same abort.

The port is the same helper, the wave64 `mul_mat` path through it, and the wave64
`mul_mat_id` path **refused**: this tree has the wave64 mat-vec ids kernel but not the
batched wave64 mat-mat ids kernel that llama carries in `mul_mm_w64.metal`, so allowing
the op would be the abort the patch exists to prevent. This card is wave32, so the
wave64 branch is never reached here and nothing changes for it.

### The mxfp4 value table in the image engine

The image tree's mxfp4 mat-vec copies the sixteen values of the lookup table into the
threadgroup memory and reads them back per weight nibble:

```metal
threadgroup float * shmem_f32 = (threadgroup float *) shmem;
shmem_f32[tiisg] = kvalues_mxfp4_f[tiisg%16];
```

The host never reserved that memory. `ggml_metal_library_get_pipeline_mul_mv` sets
`smem` for every type that needs it (the reduction buffer of the q8_0 mat-vec, the
trit table, the k-quant headers), and the MXFP4 case set none, so the pipeline got a
threadgroup memory of length 0: the sixteen writes landed outside the buffer, the table
came back as whatever was there, and every mxfp4 matmul returned `inf`. The backend
suite showed it as 20 `MUL_MAT` cases failing with `ERR = inf > 0.0005`.

llama's tree carries the reservation (`smem = 32*sizeof(float)` in the MXFP4 case).
Its upstream replaced the table with a bit trick and ToshLLM's `0079` puts the table
back for discrete AMD cards, where the trick is slower; the image tree's ggml is older
and kept the table without the reservation that goes with it.

The port is that one line in the host: the pipeline reserves the memory the kernel
writes the table into. With it the suite goes from **2536/2556** to **2556/2556**, and
the mxfp4 cases pass: the same tree, the same seed, one line apart.

### The two AMD shader compiler faults (llama.cpp #33629)

Two upstream kernels give wrong answers on an AMD card because the shader compiler
miscompiles them:

- `kernel_timestep_embedding_f32` asks `args.dim % 2 != 0` whether the dimension is odd,
  and the AMD compiler makes that true for an even dimension. The kernel then writes the
  odd element of a row that has none, and the write lands in the next row. The condition
  becomes `2*half_ < args.dim`, which says what it means.
- `kernel_concat_q` copies a quantized block with `*y = *x`, a struct copy of a
  two-byte aligned block, which the AMD compiler miscompiles. The copy goes through
  sixteen-bit units instead.

The first one is measurable. With the old condition the backend suite reports:

```
[TIMESTEP_EMBEDDING] ERR = 0.001598181 > 0.000000100 sentinel mismatch: sent_2
  TIMESTEP_EMBEDDING(type=f32,ne_a=[2,1,1,1],dim=320,max_period=10000): FAIL
```

and with the new one the op passes on the card (same tree, same seed, one line apart).
The quantized concat is not covered by the suite, which concatenates f32, so it lands as
the fix it is upstream. The third hunk of the upstream change, the `vec<half,8>` copy in
`concat_copy`, has no home here: this tree's CONCAT kernel copies element by element
and never builds a vector copy.

### What the discrete-GPU correctness family says about this tree

The upstream work for a card that is not the system's memory is a correctness family
(#19567, #19527, #20615, #29814). Measured against this tree, three of the four are
already here and the fourth does not apply:

| upstream | this tree |
|---|---|
| #19567 the concurrent dispatch on a discrete card | present: `ggml_metal_init` turns it off unless the device has unified memory, and `GGML_METAL_CONCURRENCY_ENABLE` forces it back on to test |
| #19567 the range the memset passes | present: `fillBuffer` takes `NSMakeRange(bid_dst.offs, size)` |
| #29814 the page-aligned host wrap | present and further along: `ggml_metal_device_wrap_host` keeps the wrapped host ranges in a cache, and the async paths use it |
| #20615 the allocation for a discrete GPU | covered differently: the no-copy host buffer comes back nil when the driver refuses it, and the copy then goes through a chunked staging buffer |
| #19527 managed storage for the buffers | not needed here, and measured to change nothing: the image engine copies the weights into device buffers when it loads them (`copy_to_backend` 0.06 s), and the render takes the same time with the shared buffers on and off (16.99 s against 17.01 s) |

So the family is a llama-side change, about streaming weights over PCIe, and the image
engine's copy at load time already does what managed storage would do.

## What upstream has for this card

A sweep of the upstream pull requests (llama.cpp, ggml, stable-diffusion.cpp) for AMD
Metal work turns up two families, and neither is kernel work for this card:

- **Kernel work for a card with no matrix unit**: there is almost none upstream. The
  one upstream kernel written for such a card is llama.cpp #19554 (a scalar flash
  attention, closed unmerged). Everything else upstream targets Apple silicon.
- **Discrete-GPU correctness**: a card that is not the system's memory needs the host to
  stop sharing buffers with it, to stop the driver from running commands concurrently,
  and to align the host ranges it wraps. That is where the upstream work is, and
  `patches/image-metal/` carries **none** of it.

| upstream PR | what it does | state |
|---|---|---|
| llama.cpp #19567 | disables the concurrent dispatch on a discrete AMD card (its L2 does not sync with the buffer barrier, which shows as stale reads) and fixes the range the memset passes | closed |
| llama.cpp #19527 | managed storage for the buffer allocations plus a sync after every CPU write: 5.3 → 60.4 t/s on a Radeon Pro 5300M | open |
| llama.cpp #20615 | the buffer allocation for discrete GPUs, where a host pointer is not addressable | closed |
| llama.cpp #29814 | page-aligns the host range it wraps, which the assert rejected otherwise | open |
| llama.cpp #28568 | one backend device per physical GPU (tested on an RX 6900 XT eGPU) and the same concurrency disable | open, but this tree already has all of it (see below) |
| llama.cpp #33629 | ten lines that fix two AMD shader compiler faults (a `vec<half,8>` copy in CONCAT, a quant block copy in TIMESTEP_EMBEDDING) that silently give wrong answers | open |
| llama.cpp #32542 | CONV_2D split-K with its reduce kernel: the path a card without a tensor core takes | merged, nothing to split here (see below) |
| llama.cpp #19554 | a scalar flash attention for cards without a matrix unit | closed, this tree has a fuller one (see below) |
| llama.cpp #19600 | takes the mat-vec ext path for large n on cards without a matrix unit | open, and it costs here (see below) |
| llama.cpp #33175 | checks every node of a fusion group before allowing a concurrent dispatch | merged, and ported here (see below) |
| toshllm #217 | the reclaimable VRAM accounting of a discrete card (`ggml_metal_vram_stats`) | open |

No upstream PR targets RDNA2 in Metal: every RDNA-titled pull request is HIP, Vulkan or
CUDA. The two that name a card of this family are #28568 (RX 6900 XT) and #21177 (Radeon
Pro W6900X). And the wave64 family (Polaris, Vega, GCN) does not apply here at all: this
card is wave32 with a simdgroup reduction and no matrix unit, so `patches/llama/metal/`
is mostly work for a card this machine does not have.

The first thing worth porting from that table is the discrete-GPU correctness family
(#19567, #19527, #20615, #29814): it is where wrong answers and the stalls come from on
a card like this one, and none of it is in the image engine's series yet.

### The upstream candidates, measured

The three upstream pull requests that touch kernels were tried one by one on this tree:

- **#32542 (CONV_2D split-K) has nothing to split.** The split is over the K axis of
  `kernel_conv_2d_mm`, and this tree has no such kernel: its `conv.metal` carries the
  direct `kernel_conv_2d` and the tiled depthwise one. The matmul-shaped convolution is
  a newer upstream feature (the one the "M5" tensor path rides on), so porting the
  split means porting that feature first, which is a different piece of work.
- **#19554 (the scalar flash attention) is already covered, and then some.** The
  upstream change adds one scalar kernel for cards without a matrix unit and only for
  the head sizes 64, 128 and 256 (it asserts on anything else). This tree's port
  already has a whole AMD family: `kernel_flash_attn_ext_vec_amd`,
  `kernel_flash_attn_ext_tile_amd` and `kernel_flash_attn_ext_pf_amd`, the wave64
  twins in `fa_w64.metal`, and the head-size guard that keeps the unsupported widths
  off the card.
- **#19600 (the ext path for large n) costs 16 % here.** The change lifts the ext
  path's column bound on a card without a matrix unit. Applied to this tree, the
  Qwen-Image 2.1 render at 768×768 goes from **42.60 s to 49.42 s** (same seed, same
  models, same prompt) and the image changes. The reason is that this tree has the
  manual tiled matmul for large n (the port's own work), so the ext path is not the
  only option here; upstream needs the ext path because the llama tree has neither a
  matrix unit nor a manual matmul. The change was measured, reverted, and the tree is
  back to 42.50 s with the same image.
- **#33175 (the fusion concurrency check) is ported.** The image tree had the same
  code as upstream did before the change: when a node starts a fusion group, the
  concurrency decision only looked at the **last** node of the group, while every
  node of a group contributes sources and destinations. The port checks all of them
  now, the way upstream does (the five lines are the upstream ones verbatim). It is
  free here: the Qwen-Image 2.1 render at 512×512 takes **17.30 s and 17.32 s** with
  the check and **17.26 s and 17.33 s** without it, and all four renders are
  byte-identical (the check only decides whether a memory barrier goes between the
  nodes of a group, never what the kernels compute). It matters wherever the
  concurrent dispatch runs: this card keeps it off (the port gates it on unified
  memory, and an AMD card has none), but the fused groups go through the same path.
- **#28568 (one backend device per physical GPU) has nothing left to bring.** Its
  three parts are in the image tree already, in the port's own form:
  - the concurrent dispatch is off on a non-Apple GPU — the port gates it on
    `has_unified_memory` (an AMD card reports false), where upstream guesses from
    `gpu_family == 0`;
  - a copy between two devices falls back to the host staging path — both
    `ggml_metal_cpy_tensor_async_ex` and `ggml_metal_buffer_cpy_tensor` already
    check the device and stage through the host;
  - the device selection already prefers the discrete GPU
    (`ggml_metal_device_default_discrete`), and the multi-GPU case is reachable
    through `GGML_METAL_DEVICE_INDEX`, `GGML_METAL_DEVICES` and
    `GGML_METAL_DEVICE_LIST`, which map a slot to a physical GPU.

  For the image engine, which runs on one GPU, the upstream change would only add
  the Intel iGPU to the registry as a second device.

## Measurements

Same machine, same models, same seed (7), the stable engine and the ported engine one
after the other with nothing else on the card.

**Qwen-Image 2.1 Turbo AD-Q5_K**, VAE bf16, text encoder AD-Q4_K on the CPU, 8 steps,
512×512:

| engine | sampling | wall |
|---|---|---|
| stable (`e7b7ec6` + cherry-picks) | 22.69 s | 26.63 s |
| port (`da1c031` + the AMD series) | 18.21 s | **23.92 s** |

**MOSS-Image SFT Q4_K**, FLUX.2 small VAE, Qwen3.5 9B encoder on the CPU, 20 steps,
1024×1024:

| engine | sampling | wall |
|---|---|---|
| stable | 259.83 s | 261.12 s |
| port | 192.87 s | **207.01 s** |

Both renders are correct images (`/tmp/final-qwen-512.png`, `/tmp/final-moss-1024.png` in
the session that produced this file).

After the PR #173 port the same two renders take **17.05 s** (Qwen, 8 steps at 512×512)
and **193.22 s** (MOSS, 20 steps at 1024×1024): the same numbers within the run-to-run
noise, and both images are correct (`/tmp/wave64-qwen.png`, `/tmp/wave64-moss.png`).
After the mxfp4 port the same two renders take **16.93 s** and **195.95 s**, with the
same images (`/tmp/mxfp4-qwen2.png`, `/tmp/mxfp4-moss.png`): the port changes one
pipeline's memory reservation, so the timings cannot move.

`./scripts/test-amd-metal-port.sh` passes: the series applies to the pinned ggml, the
function constants do not collide, the dispatch gate matches the support check, and the
ggml-level API the Metal side calls is declared.

The ggml backend suite of the ported ggml (`test-backend-ops -b MTL0`) reports
**2556/2556** MUL_MAT cases passing. Before the mxfp4 port it was **2536/2556**, the 20
failures all `mxfp4` with the result `inf` (the table the kernel reads back was never
reserved, see above). Every bf16 case passes, which matters because the port emulates
bf16 (`bf16e`) on a card whose Metal has the type but no arithmetic. The MUL_MAT_ID
suite reports **3/3 backends passing**: the image tree refuses `mxfp4` for that op (the
Metal compiler faults on the expert GEMM) and runs it on the host.

## What a ship into the next tag still needs

1. **The ComfyUI node's flags.** Master prefers `--backend diffusion=metal,te=cpu`; the
   node still sends `--params-backend te=cpu`, which still parses.
2. **The device-wide free-VRAM clamp.** Master's memory manager asks the driver for the
   *device-wide* free memory, so another client on the card (ComfyUI's torch allocator, a
   browser) counts against it and the engine starts evicting and re-reading weights. The
   measurement above was taken with the card to ourselves; with a resident client the port
   is slower again. An explicit override (the engine already has `--max-vram`) is the way
   out.
3. **More model coverage.** Only Qwen-Image 2.1 and MOSS-Image SFT were rendered on this
   port. SDXL, Flux, Z-Image and the video models are unverified.

Done on this branch:

- **The server builds with the engine.** `scripts/build-engines.sh` now builds `sd-server`
  next to `sd-cli`. Its web UI is built by pnpm, and the asdf shim resolves pnpm only
  when a node version is set, so the script exports `ASDF_NODEJS_VERSION` (override with
  `SD_NODE_VERSION`, default 24.7.0). A machine without a usable pnpm gets the server
  without its UI, and a frontend build that fails is retried without it rather than
  failing the engine with it.
- **`make-app.sh` knows the split layout.** The bundle takes the engine's `kernels/`
  directory (one library per kernel plus the fingerprint) when the engine has it, and the
  single `default.metallib` when it has that instead. The server is not bundled: the app
  spawns `sd-cli` in standalone mode, and the ComfyUI plugin runs the server from the
  engine build.
- **The wave64 mul_mat allowlist (llama's PR #173) is in the image engine.** The
  `0082` patch's helper was re-anchored in `patches/image-metal/0003-metal-host.patch`,
  the wave64 `mul_mat` path runs through it, and the wave64 `mul_mat_id` path is refused
  because this tree has no batched wave64 mat-mat ids kernel. The series was regenerated
  against the pinned ggml and the round trip (apply from the pin → byte-identical tree)
  holds.
- **The mxfp4 value table has its memory (llama's `0079`).** The host reserves the
  threadgroup memory the mxfp4 mat-vec writes its lookup table into, which the image
  tree's ggml never did. The backend suite goes from 2536/2556 to 2556/2556 MUL_MAT
  cases, the 20 `mxfp4` failures (`ERR = inf`) are gone, and the series was regenerated
  with the round trip holding.
- **The two AMD shader compiler faults are fixed (llama.cpp #33629).** The timestep
  embedding asks whether a dimension is odd with a test the AMD compiler gets wrong,
  and the quantized concat copies a block in one struct copy the compiler also gets
  wrong. The timestep embedding fails the backend suite on this card without the fix
  (a sentinel mismatch) and passes with it.


## Reproduction

```sh
# build the ported engine beside the stable one
cd ~/development/toshllm
SD_BUILD_DIR=build-static-next SKIP_LLAMA=1 SKIP_WHISPER=1 ./scripts/build-engines.sh

# Qwen-Image 2.1
M=/Volumes/Sdiffusion/python/stable-diffusion-webui/models
vendor/stable-diffusion.cpp/build-static-next/bin/sd-cli \
  --diffusion-model $M/Stable-diffusion/QwenImage/Turbo/Qwen-Image-2.1-Turbo-AD-Q5_K.gguf \
  --vae $M/VAE/qwen_image_2.1_vae_bf16.safetensors \
  --llm $M/text_encoder/Qwen-Image-2.1-Turbo-Uncensored-AD-Q4_K.gguf \
  --params-backend te=cpu --flash-attn off,diffusion=on \
  -p "a red fox in snow, studio photo" --steps 8 -W 512 -H 512 --seed 7 -o /tmp/qwen.png

# MOSS-Image SFT
vendor/stable-diffusion.cpp/build-static-next/bin/sd-cli \
  --diffusion-model $M/Stable-diffusion/MOSSImage/MOSS-Image-SFT-Q4_K.gguf \
  --vae $M/VAE/flux2-vae_small.safetensors \
  --llm $M/text_encoder/Qwen3.5-9B-Q4_K_M.gguf \
  --tokenizer $M/text_encoder/tokenizer_qwen3.5.json \
  --params-backend te=cpu \
  -p "a festival dancer in a white bowler hat, smiling warmly at the camera" \
  --steps 20 --cfg-scale 3.0 -W 1024 -H 1024 --seed 7 -o /tmp/moss.png

# port integrity
./scripts/test-amd-metal-port.sh
```

## Risks

- The vendor tree is the source of the patches: a hand edit there must be folded back
  into `patches/image-metal/` before the next build, or the next build loses it.
- The series is cut against `5db9ef67`; a ggml bump needs the three patches re-cut (the
  regen is mechanical: apply the series, edit the tree, `git diff` the same file set).
- The engine-side patches are cut against `da1c031` and master moves fast.
