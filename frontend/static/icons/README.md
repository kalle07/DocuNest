# InvenLens brand assets

All product marks in this directory follow one visual system: a white document, blue text lines, a glass magnifier, and blue/gold nest ribbons. The primary palette is deep navy, electric blue/cyan, and warm amber.

## Production assets

| File | Dimensions | Purpose |
|---|---:|---|
| `invenlens-mark.png` | 1024 × 1024 | Transparent master mark (no app tile) |
| `invenlens-1024.png` | 1024 × 1024 | Primary app tile at master resolution |
| `invenlens.ico` | 16–256 px | Windows executable, Tkinter, shortcuts, installer and favicon |
| `invenlens-16.png` … `invenlens-512.png` | Corresponding square sizes | UI, favicon, browser and PWA assets |
| `invenlens-512-maskable.png` | 512 × 512 | Mask-safe PWA icon with central safe area |
| `invenlens-180.png` | 180 × 180 | Apple touch icon |
| `invenlens-wordmark.png` | 1600 × 380 | Horizontal white wordmark for dark backgrounds |
| `invenlens-wordmark-dark.png` | 1600 × 380 | Horizontal navy wordmark for light backgrounds |
| `invenlens-wordmark-compact.png` | 900 × 260 | Compact transparent lockup |
| `invenlens-wordmark.svg` | 800 × 190 | SVG wordmark for scalable web use |
| `invenlens-installer-55.bmp` | 55 × 55 | Inno Setup modern wizard small image |
| `invenlens-installer-banner.png` | 900 × 260 | Wide installer/product banner |
| `invenlens-installer-banner.bmp` | 900 × 260 | BMP version of the wide banner |
| `invenlens-splash.png` | 1920 × 1080 | Optional startup/onboarding artwork |
| `invenlens-mark-monochrome.png` | 1024 × 1024 | Single-ink companion mark |
| `site.webmanifest` | JSON | PWA metadata and icon declarations |

## Palette

- Deep navy: `#07183E`
- Navy blue: `#083077`
- Electric blue: `#0073F5`
- Cyan: `#29CFFF`
- Amber: `#FFA400`
- White: `#F5F8FF`

## Application integration

- PyInstaller and Tkinter use `invenlens.ico`.
- Tkinter window header and web header use `invenlens-48.png`.
- Inno Setup uses `invenlens.ico` and `invenlens-installer-55.bmp`.
- Browser favicon and Apple touch icon are declared in `frontend/index.html`.
- The web manifest declares standard and mask-safe PWA icons.
- `invenlens-splash.png` and the horizontal banner are supplied as reusable artwork; they are not forced into the current application startup flow.

The master mark is derived from the selected blue-and-gold nest/document/loupe concept. The old purple leaf artwork is no longer used.
