"""
batch_runner.py — SDXL Batch Runner con modelo persistente en memoria
======================================================================

El modelo base se carga UNA SOLA VEZ al arrancar (sin LoRAs hardcodeados).
Luego se acepta un JSON con un array de jobs para procesarlos todos
sin reiniciar el proceso. Ideal para matrices de variaciones de cámara.

MODOS DE USO
------------

1) Archivo JSON con múltiples jobs:
   python batch_runner.py --jobs camera_matrix.json

2) Prompt único desde CLI (se envuelve internamente como un job de 1):
   python batch_runner.py --prompt "masterpiece, 1girl, ..." --output "out.png"

3) Matriz de ángulos de cámara automática (genera JSON + grilla compuesta):
   python batch_runner.py --matrix --prompt "masterpiece, 1girl, ..." --grid 2x3

FORMATO DEL JSON
----------------
[
  {
    "prompt":     "masterpiece, 1girl, eye level shot, ...",   # obligatorio
    "neg_prompt": "lowres, bad anatomy, ...",                  # opcional
    "steps":      25,                                          # opcional
    "cfg":        5.5,                                         # opcional
    "width":      1024,                                        # opcional
    "height":     1536,                                        # opcional
    "seed":       -1,                                          # opcional, -1=aleatorio
    "output":     "angle_eye_level.png"                        # opcional
  },
  { ... },
  ...
]
"""

import os
import gc
import sys
import json
import time
import argparse
import math
from datetime import datetime
from pathlib import Path

import torch
from diffusers import StableDiffusionXLPipeline, EulerAncestralDiscreteScheduler
from diffusers.models.attention_processor import AttnProcessor2_0
from PIL import Image

# Reducir fragmentación de VRAM
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# ==========================================
# DEFAULTS de generación (se usan cuando el job no los especifica)
# ==========================================
DEFAULTS = dict(
    neg_prompt="lowres, bad anatomy, bad hands, text, error, worst quality, jpeg artifacts",
    steps=25,
    cfg=5.5,
    width=1024,
    height=1536,
    seed=-1,
)

# ==========================================
# ÁNGULOS DE CÁMARA predefinidos para --matrix
# Prefijos que se INSERTAN al inicio del prompt positivo.
# El agente puede usar estos mismos tags en sus prompts manuales.
# ==========================================
CAMERA_ANGLES = [
    ("top_down",    "top-down view, overhead shot, bird's eye view"),
    ("high_angle",  "high angle shot, shot from above, looking down"),
    ("eye_level",   "eye level shot, straight on, face to camera"),
    ("low_angle",   "low angle shot, shot from below, looking up"),
    ("side_left",   "side view, left profile, lateral shot"),
    ("side_right",  "side view, right profile, lateral shot"),
    ("three_q",     "three-quarter view, 3/4 angle shot"),
    ("back",        "back view, seen from behind, rear shot"),
]

# ==========================================
# 1. RUTAS
# ==========================================
COMFYUI_ROOT    = os.path.expanduser("~/ComfyUI-Easy-Install/ComfyUI-Easy-Install/ComfyUI")
CHECKPOINT_PATH = os.path.join(COMFYUI_ROOT, "models", "checkpoints",
                               "realismIllustriousBy_v55FP16.safetensors")

# ==========================================
# 2. CARGA DEL PIPELINE (se ejecuta UNA SOLA VEZ al importar)
# ==========================================
print("\n" + "="*60)
print(" SDXL Batch Runner — cargando modelo (solo esta vez)")
print("="*60)

t0 = time.time()

print("[1/3] Cargando checkpoint en CPU...")
pipe = StableDiffusionXLPipeline.from_single_file(
    CHECKPOINT_PATH,
    torch_dtype=torch.float16,
    use_safetensors=True,
    local_files_only=True,
    device_map=None,
)
pipe = pipe.to("cpu")
pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)

print("[2/3] Configurando atención y VAE...")
pipe.unet.set_attn_processor(AttnProcessor2_0())
pipe.disable_attention_slicing()
pipe.vae.enable_slicing()
pipe.vae.to(torch.float16)

print("[3/3] Activando CPU offload inteligente...")
pipe.enable_model_cpu_offload()

load_time = time.time() - t0
print(f"\n✓ Modelo listo en {load_time:.1f}s — listo para recibir jobs\n")


# ==========================================
# 3. ENCODING — sin Compel, directo contra los encoders del pipe
#
#    Compel 2.3.0 tiene un bug en get_pooled_embeddings que afecta
#    TODOS los prompts (no solo negativos cortos): tokeniza con
#    max_length=77 y OpenCLIP recibe BOS+77+EOS=78 → ValueError.
#
#    Solución: encodear ambos prompts directamente.
#    Para soportar prompts >77 tokens implementamos chunking manual:
#      - Dividir los token_ids en ventanas de 77 (con overlap de 1
#        token especial en cada extremo).
#      - Encodear cada chunk por separado.
#      - Concatenar los hidden states de todos los chunks.
#      - El negativo siempre cabe en 77 tokens → un solo chunk,
#        se rellena con ceros hasta igualar el largo del positivo.
# ==========================================

CHUNK_SIZE = 77   # max_position_embeddings de OpenCLIP (sin contar BOS/EOS)
EMBED_DIM  = 2048 # 768 (CLIP-L) + 1280 (OpenCLIP-ViT-bigG)


def _encode_single_chunk(ids1, mask1, ids2, mask2, device, dtype):
    """
    Llama a ambos encoders para un par de tensores de tokens ya preparados
    (shape [1, 77]) y devuelve (hidden_states [1,77,2048], pooled [1,1280]).
    Los encoders se mueven a CUDA temporalmente y vuelven a CPU al salir.
    """
    pipe.text_encoder.to(device)
    pipe.text_encoder_2.to(device)
    try:
        with torch.inference_mode():
            out1 = pipe.text_encoder(
                ids1.to(device), attention_mask=mask1.to(device),
                output_hidden_states=True,
            )
            out2 = pipe.text_encoder_2(
                ids2.to(device), attention_mask=mask2.to(device),
                output_hidden_states=True,
            )
        h1     = out1.hidden_states[-2].to(dtype)   # [1, 77, 768]
        h2     = out2.hidden_states[-2].to(dtype)   # [1, 77, 1280]
        pooled = out2.text_embeds.to(dtype)          # [1, 1280]
        return torch.cat([h1, h2], dim=-1), pooled  # [1, 77, 2048]
    finally:
        pipe.text_encoder.to("cpu")
        pipe.text_encoder_2.to("cpu")


def _tokenize_to_chunks(text: str):
    """
    Tokeniza `text` con ambos tokenizers y divide en chunks de CHUNK_SIZE.
    Cada chunk se construye como: [BOS] + tokens[i:i+CHUNK_SIZE] + [EOS] + [PAD...]
    de modo que el tensor final siempre tiene shape [1, 77].

    Retorna lista de tuplas (ids1, mask1, ids2, mask2) listas para el encoder.
    """
    # Tokenizar sin padding ni truncado para obtener la secuencia completa
    raw1 = pipe.tokenizer(text, truncation=False, return_tensors="pt")
    raw2 = pipe.tokenizer_2(text, truncation=False, return_tensors="pt")

    # Quitar BOS/EOS que añade el tokenizer automáticamente
    tokens1 = raw1.input_ids[0][1:-1]  # [N]
    tokens2 = raw2.input_ids[0][1:-1]  # [N]

    # IDs especiales
    bos1, eos1, pad1 = pipe.tokenizer.bos_token_id,     pipe.tokenizer.eos_token_id,     pipe.tokenizer.pad_token_id
    bos2, eos2, pad2 = pipe.tokenizer_2.bos_token_id,   pipe.tokenizer_2.eos_token_id,   pipe.tokenizer_2.pad_token_id

    n_tokens = max(len(tokens1), len(tokens2))
    # Al menos un chunk aunque el prompt sea vacío
    n_chunks  = max(1, math.ceil(n_tokens / CHUNK_SIZE))

    chunks = []
    for i in range(n_chunks):
        s, e = i * CHUNK_SIZE, (i + 1) * CHUNK_SIZE

        def build(tokens, bos, eos, pad):
            chunk = tokens[s:e].tolist()
            # BOS + chunk + EOS
            seq = [bos] + chunk + [eos]
            # Pad hasta 77
            seq = seq[:77]  # truncar si >77 (no debería pasar con CHUNK_SIZE=75 efectivo)
            seq += [pad] * (77 - len(seq))
            ids  = torch.tensor([seq], dtype=torch.long)
            mask = (ids != pad).long()
            return ids, mask

        ids1, mask1 = build(tokens1, bos1, eos1, pad1)
        ids2, mask2 = build(tokens2, bos2, eos2, pad2)
        chunks.append((ids1, mask1, ids2, mask2))

    return chunks


def _encode_text(text: str, device="cuda", dtype=torch.float16):
    """
    Encodea un texto de longitud arbitraria mediante chunking manual.
    Retorna (embeds [1, seq_len, 2048], pooled [1, 1280]).
    El pooled viene solo del primer chunk (donde está el contenido semántico
    principal), que es la convención que usa SDXL internamente.
    """
    chunks = _tokenize_to_chunks(text)
    all_hidden = []
    pooled_out = None

    for i, (ids1, mask1, ids2, mask2) in enumerate(chunks):
        hidden, pooled = _encode_single_chunk(ids1, mask1, ids2, mask2, device, dtype)
        all_hidden.append(hidden)
        if i == 0:
            pooled_out = pooled

    embeds = torch.cat(all_hidden, dim=1)  # [1, n_chunks*77, 2048]
    return embeds, pooled_out


def _encode_prompts(prompt: str, neg_prompt: str, device="cuda", dtype=torch.float16):
    """
    Encodea positivo (con chunking para >77 tokens) y negativo (un chunk,
    relleno con ceros hasta igualar el largo del positivo).

    Retorna (pos_embeds, neg_embeds, pos_pooled, neg_pooled).
    """
    pos_embeds, pos_pooled = _encode_text(prompt,     device, dtype)
    neg_embeds, neg_pooled = _encode_text(neg_prompt, device, dtype)

    # Igualar sequence length rellenando con ceros
    pos_len = pos_embeds.shape[1]
    neg_len = neg_embeds.shape[1]
    if neg_len < pos_len:
        pad = torch.zeros(1, pos_len - neg_len, EMBED_DIM, device=device, dtype=dtype)
        neg_embeds = torch.cat([neg_embeds, pad], dim=1)
    elif neg_len > pos_len:
        pad = torch.zeros(1, neg_len - pos_len, EMBED_DIM, device=device, dtype=dtype)
        pos_embeds = torch.cat([pos_embeds, pad], dim=1)

    return pos_embeds, neg_embeds, pos_pooled, neg_pooled


# ==========================================
# 4. FUNCIÓN DE GENERACIÓN INDIVIDUAL
#    El modelo ya está en memoria; esto solo hace el forward pass.
# ==========================================
def generate_one(job: dict, job_index: int = 0, total: int = 1) -> Image.Image:
    """
    Genera una imagen a partir de un dict de job.
    Todos los campos excepto 'prompt' son opcionales (usan DEFAULTS).

    Retorna la imagen PIL (también la guarda si job['output'] está definido).
    """
    prompt     = job["prompt"]
    neg_prompt = job.get("neg_prompt", DEFAULTS["neg_prompt"])
    steps      = job.get("steps",      DEFAULTS["steps"])
    cfg        = job.get("cfg",        DEFAULTS["cfg"])
    width      = job.get("width",      DEFAULTS["width"])
    height     = job.get("height",     DEFAULTS["height"])
    seed       = job.get("seed",       DEFAULTS["seed"])
    output     = job.get("output",     None)

    generator = torch.Generator("cpu").manual_seed(seed) if seed != -1 else None

    label = job.get("label", f"job_{job_index+1:03d}")
    print(f"\n[{job_index+1}/{total}] {label}")
    print(f"  prompt    : {prompt[:90]}{'...' if len(prompt)>90 else ''}")
    print(f"  steps/cfg : {steps} / {cfg}  |  size: {width}x{height}  |  seed: {seed}")

    t_start = time.time()

    prompt_embeds, neg_embeds, pooled, neg_pooled = _encode_prompts(prompt, neg_prompt)
    print(f"  embeds    : pos={tuple(prompt_embeds.shape)}  neg={tuple(neg_embeds.shape)}")

    with torch.inference_mode():
        imagen = pipe(
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=neg_embeds,
            pooled_prompt_embeds=pooled,
            negative_pooled_prompt_embeds=neg_pooled,
            num_inference_steps=steps,
            guidance_scale=cfg,
            width=width,
            height=height,
            generator=generator,
        ).images[0]

    elapsed = time.time() - t_start
    print(f"  ✓ generada en {elapsed:.1f}s", end="")

    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        imagen.save(output)
        print(f"  → guardada en '{output}'", end="")
    print()

    return imagen


# ==========================================
# 5. BATCH RUNNER — procesa lista de jobs
# ==========================================
def run_batch(jobs: list[dict], output_dir: str = ".") -> list[Image.Image]:
    """
    Procesa todos los jobs secuencialmente con el modelo ya cargado.
    Si un job no tiene 'output', genera el nombre automáticamente.

    Retorna lista de imágenes PIL en el mismo orden.
    """
    total  = len(jobs)
    images = []

    print(f"\n{'='*60}")
    print(f"  BATCH: {total} imagen(es) a generar")
    print(f"{'='*60}")
    t_batch = time.time()

    for i, job in enumerate(jobs):
        # Auto-nombre si no viene en el job
        if "output" not in job:
            label  = job.get("label", f"img_{i+1:03d}")
            job["output"] = os.path.join(output_dir, f"{label}.png")

        img = generate_one(job, job_index=i, total=total)
        images.append(img)

        # Liberar cache entre generaciones (no descarga el modelo)
        torch.cuda.empty_cache()

    total_time = time.time() - t_batch
    avg        = total_time / total if total else 0
    print(f"\n{'='*60}")
    print(f"  Batch completo: {total} imágenes en {total_time:.1f}s  (≈{avg:.1f}s/img)")
    print(f"{'='*60}\n")

    return images


# ==========================================
# 6. GRILLA COMPUESTA — ensambla imágenes en una cuadrícula
# ==========================================
def make_grid(images: list[Image.Image], cols: int, output_path: str,
              labels: list[str] = None, padding: int = 8) -> Image.Image:
    """
    Ensambla una lista de imágenes PIL en una cuadrícula de `cols` columnas.
    Añade etiquetas de ángulo en la esquina superior izquierda si se proveen.
    """
    from PIL import ImageDraw, ImageFont

    rows     = math.ceil(len(images) / cols)
    cell_w   = images[0].width
    cell_h   = images[0].height
    grid_w   = cols * cell_w + (cols + 1) * padding
    grid_h   = rows * cell_h + (rows + 1) * padding

    grid = Image.new("RGB", (grid_w, grid_h), color=(15, 15, 20))  # fondo oscuro
    draw = ImageDraw.Draw(grid)

    # Intentar cargar fuente; caer a default si no hay ninguna disponible
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
    except Exception:
        font = ImageFont.load_default()

    for idx, img in enumerate(images):
        row = idx // cols
        col = idx  % cols
        x   = padding + col * (cell_w + padding)
        y   = padding + row * (cell_h + padding)
        grid.paste(img, (x, y))

        if labels and idx < len(labels):
            # Sombra + texto
            lbl = labels[idx]
            draw.text((x + 9,  y + 9),  lbl, fill=(0, 0, 0),       font=font)
            draw.text((x + 8,  y + 8),  lbl, fill=(255, 220, 255),  font=font)

    grid.save(output_path)
    print(f"[Grid] Grilla guardada → '{output_path}'  ({cols}x{rows})")
    return grid


# ==========================================
# 7. GENERADOR DE MATRIZ DE CÁMARA
#    A partir de un prompt base, genera N variaciones con distintos ángulos.
# ==========================================
def build_camera_matrix_jobs(base_prompt: str, angles: list[tuple],
                              base_job: dict, output_dir: str) -> list[dict]:
    """
    Construye la lista de jobs insertando el tag de ángulo al inicio del prompt.
    `base_job` puede contener neg_prompt, steps, cfg, width, height, seed comunes.
    """
    jobs = []
    for name, tag in angles:
        job = {**base_job}  # copiar parámetros comunes
        job["prompt"] = f"{tag}, {base_prompt}"
        job["label"]  = name
        job["output"] = os.path.join(output_dir, f"{name}.png")
        jobs.append(job)
    return jobs


# ==========================================
# 8. CLI
# ==========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SDXL Batch Runner — modelo persistente, jobs en JSON o CLI.",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="""
EJEMPLOS
--------
# JSON con array de jobs:
  python batch_runner.py --jobs my_jobs.json --outdir ./renders

# Prompt único desde CLI:
  python batch_runner.py --prompt "masterpiece, 1girl, eye level, ..." --output out.png

# Matriz de cámara automática (6 ángulos, grilla 2 columnas):
  python batch_runner.py --matrix --prompt "masterpiece, 1girl, ..." --grid 2 --outdir ./matrix

# Matriz con solo 4 ángulos específicos:
  python batch_runner.py --matrix --prompt "..." --angles eye_level,high_angle,low_angle,back --grid 2
""",
    )

    # --- Modos mutuamente excluyentes ---
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--jobs",   type=str, help="Ruta a un archivo JSON con array de jobs.")
    mode.add_argument("--prompt", type=str, help="Prompt único (modo CLI simple).")
    mode.add_argument("--matrix", action="store_true",
                      help="Generar matriz de ángulos de cámara (requiere --prompt).")

    # --- Parámetros de generación (para --prompt y --matrix) ---
    parser.add_argument("--neg_prompt", "-n", type=str,   default=None,
                        help="Prompt negativo (usa default si no se especifica).")
    parser.add_argument("--steps",  "-s", type=int,   default=None)
    parser.add_argument("--cfg",    "-g", type=float, default=None)
    parser.add_argument("--width",  "-W", type=int,   default=None)
    parser.add_argument("--height", "-H", type=int,   default=None)
    parser.add_argument("--seed",         type=int,   default=None,
                        help="Semilla. -1=aleatorio. Si no se especifica, usa -1.")

    # --- Salida ---
    parser.add_argument("--output", "-o",  type=str, default=None,
                        help="Ruta de salida para --prompt. (default: output_<timestamp>.png)")
    parser.add_argument("--outdir",        type=str, default=".",
                        help="Directorio de salida para --jobs y --matrix. (default: .)")

    # --- Opciones de matriz ---
    parser.add_argument("--grid",    type=int, default=2,
                        help="Número de COLUMNAS de la grilla compuesta. (default: 2)")
    parser.add_argument("--angles",  type=str, default=None,
                        help=("Subset de ángulos separados por coma.\n"
                              "Disponibles: " + ", ".join(n for n, _ in CAMERA_ANGLES) + "\n"
                              "(default: todos)"))
    parser.add_argument("--no-grid", action="store_true",
                        help="No generar imagen compuesta de grilla al final.")

    args = parser.parse_args()

    # ------------------------------------------------------------------
    outdir = args.outdir
    Path(outdir).mkdir(parents=True, exist_ok=True)

    # Construir parámetros base opcionales (solo los que el usuario pasó)
    base_overrides = {}
    if args.neg_prompt is not None: base_overrides["neg_prompt"] = args.neg_prompt
    if args.steps      is not None: base_overrides["steps"]      = args.steps
    if args.cfg        is not None: base_overrides["cfg"]         = args.cfg
    if args.width      is not None: base_overrides["width"]       = args.width
    if args.height     is not None: base_overrides["height"]      = args.height
    if args.seed       is not None: base_overrides["seed"]        = args.seed

    # ------------------------------------------------------------------
    # MODO 1: JSON con array de jobs
    # ------------------------------------------------------------------
    if args.jobs:
        with open(args.jobs, "r", encoding="utf-8") as f:
            jobs = json.load(f)
        print(f"[CLI] {len(jobs)} job(s) cargados desde '{args.jobs}'")

        # Los overrides de CLI tienen precedencia sobre los del JSON
        for job in jobs:
            job.update({k: v for k, v in base_overrides.items() if k not in job})

        images = run_batch(jobs, output_dir=outdir)

    # ------------------------------------------------------------------
    # MODO 2: Prompt único
    # ------------------------------------------------------------------
    elif args.prompt and not args.matrix:
        ts     = datetime.now().strftime("%Y%m%d_%H%M%S")
        output = args.output or os.path.join(outdir, f"output_{ts}.png")
        job    = {"prompt": args.prompt, "output": output, "label": "single", **base_overrides}
        generate_one(job, job_index=0, total=1)

    # ------------------------------------------------------------------
    # MODO 3: Matriz de ángulos de cámara
    # ------------------------------------------------------------------
    elif args.matrix:
        if not args.prompt:
            parser.error("--matrix requiere --prompt")

        # Filtrar ángulos si el usuario especificó un subset
        if args.angles:
            requested = [a.strip() for a in args.angles.split(",")]
            angles    = [(n, t) for n, t in CAMERA_ANGLES if n in requested]
            if not angles:
                parser.error(f"Ningún ángulo reconocido. Disponibles: {[n for n,_ in CAMERA_ANGLES]}")
        else:
            angles = CAMERA_ANGLES

        print(f"[Matrix] {len(angles)} ángulo(s): {[n for n,_ in angles]}")

        jobs   = build_camera_matrix_jobs(args.prompt, angles, base_overrides, outdir)
        images = run_batch(jobs, output_dir=outdir)
        labels = [n for n, _ in angles]

        if not args.no_grid:
            ts         = datetime.now().strftime("%Y%m%d_%H%M%S")
            grid_path  = os.path.join(outdir, f"grid_{ts}.png")
            make_grid(images, cols=args.grid, output_path=grid_path, labels=labels)

    sys.exit(0)
