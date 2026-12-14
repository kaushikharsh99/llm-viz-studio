## Summary

Describe the purpose of this pull request and link any related issues (e.g. `Closes #1`).

## Changes Made

- ...

## Scope & Modalities Touched

- [ ] Frontend Core Spec / Families / Domains / SafeTensors (`spec.ts`, `families/*`, `domains/*`, `mapping.ts`, `tensors.ts`, `api.ts`)
- [ ] Semantic & Composable 2D Engine (`engine/semantic/*`, `engine/domains/composableRenderer.ts`)
- [ ] Three.js WebGL2 3D & Flow Simulation (`Scene3DCanvas.tsx`, `atlas/*`, `scene3dModels.ts`, `flowSimulation.ts`)
- [ ] Application UI, Walkthrough & Feedback Modals (`App.tsx`, `DiagramView.tsx`, `CustomModelRequestModal.tsx`, `InferenceWalkthrough.tsx`, `style.css`)
- [ ] Backend Parity (`backend/app/*`)
- [ ] Documentation / Build / Tests / CI

## Verification Checklist

- [ ] `npm run check` passes locally (hygiene, typecheck, `vitest run`, `vite build`, bundle budget, backend `compileall`/`pytest`)
- [ ] `npm run check:all` passes when UI, 2D/3D engines, shaders, or camera flow changed (`test_detailed_subfamilies.py --all` + `e2e_webgl_smoke.py`)
- [ ] Zero fabricated parameter counts or masks (verified vs config estimate provenance preserved)
- [ ] Zero Unicode emojis in `frontend/src/**` and `backend/app/**`
