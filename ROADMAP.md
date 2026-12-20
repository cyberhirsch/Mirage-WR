# Mirage WR roadmap

Status: **Done**, **Open**, **Planned**, **Idea**.

## 0.5 — portrait lighting (current)

| Item | Status | Notes |
| --- | --- | --- |
| Five photometric light shapes, spot cones, barn doors | Done | Within 1/3 stop of Unreal |
| Skin SSS, hair cards, eyes | Done | |
| Dynamic BVH refit for skinned characters | Done | |
| Texture arrays per size class (512 to 8192) | Done | WebGPU has no bindless textures; LightStudio picks the size per quality level |
| Brow and lash thickness after the 2048 change | Done | Widened strand masks |
| Hair colour from Unreal's melanin parameters | Open | |
| Load time per texture size | Done | MetaHuman: 512 px 0.1 s / 15 MB, 4096 px 2.6 s / 516 MB, source (8192) 6.0 s / 900 MB |

## 0.6 — a library of its own

| Item | Status | Notes |
| --- | --- | --- |
| Licence | Planned | The repository is public without one, so all rights are reserved until one is chosen |
| Tests in this repository | Planned | Bring the 27 end-to-end tests over from LightStudio Web, runnable headless |
| Example page | Planned | One self-contained scene: cyclorama, sphere, one light, an HDR environment |
| API reference | Planned | Geometry, material, light and camera records |
| npm package | Idea | `package.json`, versioned releases |
| LightStudio Web uses this repository | Planned | One source instead of two copies |

## 0.7 — renderer

| Item | Status | Notes |
| --- | --- | --- |
| glTF loader | Planned | Meshes, PBR materials, textures, lights (KHR_lights_punctual) |
| Multiple importance sampling of lights and environment | Planned | Less noise on glossy surfaces |
| Russian roulette and more bounces | Planned | Today 3 bounces |
| Variance-guided à-trous denoiser | Done | Spatial SVGF on irradiance, five passes |
| Temporal denoising for moving cameras | Done | SVGF mode: reprojected history counts as up to 8 samples |
| Neural denoiser for finished stills | Done | OIDN mode via oidn-webgpu, on the converged image; weights from a CDN |
| Own small neural denoiser | Idea | A light network trained on Mirage WR images, fast enough for the live view |
| Energy compensation for rough metal | Planned | The white furnace test shows a white rough metal sphere visibly darker than the background: single-scatter microfacets lose energy |
| BVH build in a Web Worker | Planned | Keeps the page responsive while loading |
| Unreal bloom | Done | UE 5 default Gaussian bloom from the engine source; not yet compared against an Unreal render |
| Unreal vignette and lens flares | Planned | On by default in UE (vignette 0.4); both touch bloom, so a pixel match needs them |
| Depth-of-field-safe denoiser guides | Planned | Depth and normal guides come from one lens sample: in out-of-focus areas the filter stops at edges that are not in the image (blotchy bokeh, faint outlines) and SVGF loses history. Average them over all samples, as albedo already is |
| Texture mip maps and ray-cone LOD | Done | Mip chain per texture-array layer on upload (2x2 box); LOD from a ray cone on every hit, alpha-tested cards included, so 2048–4096 px coverage masks keep their average coverage. Demo scene "Texture Filtering". `mipmaps` and `lodBias` on the renderer |
| Anisotropic texture filtering | Planned | Isotropic mips blur floors and cards at grazing angles; several taps along the footprint's long axis would keep them sharp |
| Compressed textures (BC, ASTC) | Idea | Smaller downloads and GPU memory |
| Transmission (glass, water) | Idea | |

## Later

| Item | Status | Notes |
| --- | --- | --- |
| Parity checks against Mirage RS and Cycles | Idea | Same scene, same lights; brightness and noise compared |
| Spectral rendering | Idea | As Mirage RS's dispersion |
| Fallback when WebGPU limits are low (mobile) | Idea | Smaller textures, fewer layers |
