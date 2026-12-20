# Mirage Web Renderer

A progressive path tracer for the browser, written in raw WebGPU (WGSL compute shaders), no framework.
**[Live demo](https://cyberhirsch.github.io/Mirage-WR/)**
Part of the Mirage family: **Mirage RS** (CUDA/OptiX path tracer for Blender), **Mirage RT** (real time),
**Mirage NPR** (stylised) and **Mirage WR** (this, the web).

Version 0.5. Built for portrait lighting: photometric lights, skin, hair cards and eyes, with lighting
checked against Unreal within 1/3 stop.

## Features

- **Lights**: five photometric shapes (sphere, rectangle, polygon, ring, dish) in nits, with spot cones,
  barn doors and visibility to the camera.
- **Materials**: standard (roughness, metallic, specular F0), skin with subsurface scattering, alpha-tested
  cards (hair, brows, lashes; stochastic), cornea and housing types; albedo, normal and roughness maps.
- **Environment**: HDR equirect map with importance sampling (CDF), rotation and scale, or a flat colour.
- **Camera**: physical (focal length in mm, sensor size, f-number, focus distance), depth of field.
- **Geometry**: binned-SAH BVH (12 bins per axis); a static set plus a dynamic set that refits each frame,
  for skinned characters.
- **Textures**: one texture array per size class (512, 1024, 2048, 4096, 8192), since WebGPU has no bindless
  textures. `addTexture` puts an image in the smallest class that holds it and returns `class * 65536 + layer`.
  Every layer gets a full mip chain (2x2 box filter, +33 % memory). The mip level comes from a ray cone
  (Ray Tracing Gems, ch. 20): a camera ray starts one pixel wide, each bounce widens it by the surface
  roughness, and the footprint area on the triangle picks the level. Alpha-tested cards use the same level, so
  thin strands keep their average coverage. `r.mipmaps = false` samples mip 0 only; `r.lodBias` shifts the level
  (+1 = one level blurrier). Mips are isotropic: floors at grazing angles blur somewhat.
- **Denoisers** (`post.denoiser`; `post.denoise = false` turns them off):
  - `'atrous'` (default): an edge-avoiding à-trous wavelet filter guided by variance. It filters irradiance
    (radiance divided by the mean first-hit albedo), so textures stay sharp, stops at normal and depth
    edges, and follows each pixel's noise, so it fades out by itself as the image converges.
  - `'svgf'`: the same plus temporal reprojection. When the camera moves, the last result is reprojected into
    the new view and counts as up to 8 samples; disoccluded pixels start fresh.
  - `'oidn'`: Intel Open Image Denoise (via [oidn-webgpu](https://github.com/pissang/oidn-webgpu)) on the
    converged image, à-trous before that. Library and weights (about 4 MB) load from a CDN on first use;
    `oidnModuleUrl` and `oidnWeightsUrl` point elsewhere. About 0.3 s at 1557×876 on an RTX 3090.
- **Bloom** (`post.bloom`, on by default; `intensity: 0` turns it off): Unreal Engine 5's default Gaussian
  bloom, reimplemented from the 5.8 source (`bloom.wgsl.js`). Half-res 2x2 box, five 4x4-box downsamples,
  a separable Gaussian `exp(-16.7 (i/R)^2)` per stage with R = stage width x size% x 4 x 0.005 (at most 31),
  black outside the image, tint x 0.675 / 6, each stage added to the bilinear upsample of the coarser one,
  added to the image before the tone curve. Defaults: sizes 0.3 / 1 / 2 / 10 / 30 / 64 %, tints 0.3465 /
  0.138 / 0.1176 / 0.066 / 0.066 / 0.061, `quality` 5 (UE `r.BloomQuality`). Not included: Unreal's vignette
  (0.4 by default) and lens flares, which also touch bloom there. `readHDR()` returns the image before bloom.
- **Resolve**: screen-space skin SSS sized in millimetres on the skin (`post.sssMm` widths, `post.sssMix`
  shares; sharp plus one wide Gaussian per channel, after d'Eon and Luebke's skin fit), white balance, exposure, false colour, zebra; readback as sRGB pixels
  or HDR.

## Files

| File | Content |
| --- | --- |
| `mirage.js` | Host side: device, buffers, the passes (trace, denoise, resolve, blit), the public API |
| `trace.wgsl.js` | WGSL path tracer |
| `denoise.wgsl.js` | Denoisers: reprojection, demodulation and variance, five à-trous passes, OIDN input |
| `index.html` | Demo page: seven sample scenes, denoiser choice, about and roadmap |
| `bloom.wgsl.js` | Bloom: Unreal's downsample chain and Gaussian stages |
| `resolve.wgsl.js` | Resolve (SSS, white balance, exposure, false colour) and blit |
| `bvh.js` | BVH build and refit |
| `procedural.js` | Helpers: geometry builder, sphere, cyclorama |

## Usage

ES modules, no build step. Needs a browser with WebGPU (Chrome or Edge 113+, Safari 26+).

```js
import { Mirage, webgpuAvailable } from './mirage.js';

const problem = await webgpuAvailable();
if (problem) throw new Error(problem);

const canvas = document.querySelector('canvas');
const r = await Mirage.create(canvas);
r.resize(canvas.width, canvas.height);

// Geometry, per triangle: pos and nrm 9 floats, uv 6 floats (optional), mat 1 index.
r.setStatic({ pos, nrm, uv, mat });

r.setMaterials([{ albedo: [0.8, 0.8, 0.8], rough: 0.5, metal: 0 }]);
r.setLights([{ pos: [0, 2, 2], shape: 1, normal: [0, -0.7, -0.7], tangent: [1, 0, 0],
               a: 0.5, b: 0.5, area: 1.0, radiance: [500, 500, 500] }]);
r.setEnvColor([0.02, 0.02, 0.02]);
r.setCamera({ pos: [0, 1.6, 3], fwd: [0, 0, -1], up: [0, 1, 0],
              focalMm: 50, sensorW: 36, sensorH: 24, fNumber: 2.8, focusDist: 3 });

function frame() { r.render(); requestAnimationFrame(frame); }
frame();
```

`render()` adds samples until `maxSamples` (1024), then only resolves. Any setter restarts accumulation;
`fade()` keeps part of the history for moving geometry. Moving characters: `setDynamic()` once, then
`updateDynamic(pos, nrm)` each frame.

## Status

Developed inside LightStudio Web (a web port of the Unreal LightStudio portrait-lighting tool), where its 27
end-to-end tests run; they are not yet part of this repository. See [ROADMAP.md](ROADMAP.md).

## Links

- **Live demo: https://cyberhirsch.github.io/Mirage-WR/** (needs a WebGPU browser). Locally: serve the folder
  over HTTP (`python -m http.server`) and open [index.html](index.html).
- [ROADMAP.md](ROADMAP.md)
- WebGPU: [specification](https://www.w3.org/TR/webgpu/), [WGSL](https://www.w3.org/TR/WGSL/),
  [browser support](https://caniuse.com/webgpu)
- Denoising: Dammertz et al. 2010, [Edge-Avoiding À-Trous Wavelet Transform for fast Global Illumination
  Filtering](https://jo.dreggn.org/home/2010_atrous.pdf); Schied et al. 2017, [Spatiotemporal
  Variance-Guided Filtering](https://research.nvidia.com/publication/2017-07_spatiotemporal-variance-guided-filtering-real-time-reconstruction-path-traced);
  [Intel Open Image Denoise](https://www.openimagedenoise.org/), [oidn-webgpu](https://github.com/pissang/oidn-webgpu)
- Sample scenes: [Cornell box data](https://www.graphics.cornell.edu/online/box/data.html); Veach 1997,
  [Robust Monte Carlo Methods for Light Transport Simulation](https://graphics.stanford.edu/papers/veach_thesis/)
- Tone curve: Narkowicz 2015, [ACES Filmic Tone Mapping Curve](https://knarkowicz.wordpress.com/2016/01/06/aces-filmic-tone-mapping-curve/)

## Lineage

Rewritten from the earlier three.js WebGPU tracer used in Cybercity and Oikos (version 0.4), whose BVH it
keeps. Shares no code with Mirage RS, RT or NPR.
