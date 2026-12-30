# BimbiSafe — Protezione Privacy Volti Bambini in Video e Foto (100% Locale)

Applicazione desktop (Windows e macOS) e strumento da riga di comando per **oscurare solo i volti dei bambini** in **video e fotografie**, lasciando visibili gli adulti e senza oscurare chi è ripreso di spalle.

Tutto avviene **al 100% offline sul computer locale**: nessun file viene mai caricato online e nei video l'audio originale viene preservato.

---

## Funzionalità principali
- **Video e Foto**: supporta video (`MP4`, `MOV`, `AVI`, `MKV`, `WebM`) e immagini (`JPG`, `PNG`, `WebP`, `BMP`, `TIFF`).
- **Solo volti visibili**: usa `SCRFD` (`det_10g`) per rilevare volti frontali e di profilo ignorando chi è di spalle.
- **Riconoscimento età accurato sui bambini**: usa `FairFace ViT` insieme al raggruppamento identità `ArcFace`.
- **Conferma visiva rapida**: griglia con miniature dei volti rilevati, pulsante *Seleziona tutti*, cursore *Età ≤* in tempo reale e sfocatura gaussiana morbida a forma ovale.

---

## 1. Build automatiche su GitHub (Mac & Windows)

Il repository include il workflow GitHub Actions [`.github/workflows/build.yml`](.github/workflows/build.yml):
- Ad ogni `git push` su `main` (oppure premendo **Run workflow** nella scheda *Actions* di GitHub), GitHub compila automaticamente in cloud:
  - **`BimbiSafe-Windows-Portable`** (`BimbiSafe_Windows_Portable.zip` con `BimbiSafe.exe`)
  - **`BimbiSafe-macOS-AppleSilicon`** (`BimbiSafe_Mac.dmg` e `BimbiSafe_Mac_Portable.zip`)
- Creando un tag versione (es. `git tag v1.0.0 && git push --tags`), pubblica automaticamente anche una **GitHub Release** con i file pronti da scaricare.

---

## 2. Compilazione locale su Mac

```bash
./build_mac.sh
```
Genera in `dist/`:
- `dist/BimbiSafe.app` (trascinabile nella cartella **Applicazioni**)
- `dist/BimbiSafe_Mac.dmg` (installer disco per altri Mac)
- `dist/BimbiSafe_Mac_Portable.zip`

*(Per avviare rapidamente la finestra grafica in fase di sviluppo senza ricompilare: doppio click su `BimbiSafe.command`.)*

---

## 3. Compilazione locale su PC Windows

1. Clona il repository (o copia la cartella) su un PC Windows con Python 3.11 o 3.12 (64-bit).
2. Fai **doppio click su `build_windows.bat`** (scarica automaticamente i modelli AI se non presenti e compila tutto).
3. Troverai in `dist\`:
   - `dist\BimbiSafe\BimbiSafe.exe`
   - `dist\BimbiSafe_Windows_Portable.zip`

---

## 4. Uso da riga di comando (CLI)

```bash
# Oscurare un video o una foto in automatico
./blur_volti.sh video.mp4
./blur_volti.sh foto_festa.jpg

# Con selezione interattiva nel browser locale
./blur_volti.sh video.mp4 --select
./blur_volti.sh foto_festa.jpg --select

# Per scene affollate / bambini lontani o in corsa
./blur_volti.sh video.mp4 --select --det-size 960 --det-thresh 0.35 --interp-gap 8
```
