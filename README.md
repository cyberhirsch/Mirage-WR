# Mirage Web Renderer

A progressive path tracer for the browser, written in raw WebGPU (WGSL compute shaders), no framework.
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
- **Denoiser**: an edge-avoiding à-trous wavelet filter guided by variance (the spatial part of SVGF). It
  filters irradiance (radiance divided by first-hit albedo), so textures stay sharp, stops at normal and depth
  edges, and follows each pixel's noise, so it fades out by itself as the image converges.
- **Resolve**: screen-space skin SSS, white balance, exposure, false colour, zebra; readback as sRGB pixels
  or HDR.

## Files

| File | Content |
| --- | --- |
| `mirage.js` | Host side: device, buffers, the passes (trace, denoise, resolve, blit), the public API |
| `trace.wgsl.js` | WGSL path tracer |
| `denoise.wgsl.js` | Denoiser: demodulation and variance, then five à-trous passes |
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

## Lineage

Rewritten from the earlier three.js WebGPU tracer used in Cybercity and Oikos (version 0.4), whose BVH it
keeps. Shares no code with Mirage RS, RT or NPR.
