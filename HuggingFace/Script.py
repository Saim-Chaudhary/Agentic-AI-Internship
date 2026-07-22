"""
SIGNAL PATH — Live Language Model Visualizer
==================================================================
Design pass 4: strict layout grid, breathing room, and aligned rhythms.
Backend logic (model wrapper, background worker, pulse math) unchanged.
"""

import sys
import math
import queue
import threading
import pygame
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# ==========================================================
# CONFIG
# ==========================================================
MODEL_NAME = "distilgpt2"
SAMPLE_NODES_PER_LAYER = 12
TOP_K_DISPLAY = 8
MAX_NEW_TOKENS = 60
GEN_TOP_K = 40
GEN_TEMPERATURE = 0.85
STEP_PACING_SEC = 0.05

WINDOW_WIDTH, WINDOW_HEIGHT = 1440, 860
FPS = 60

# ---------------- Spacing scale ----------------
SP_1, SP_2, SP_3, SP_4, SP_5, SP_6, SP_7 = 8, 12, 16, 20, 24, 32, 40

# ---------------- Palette: warm paper + ink + sienna + viridian ----------------
PAPER           = (242, 239, 230)     # #F2EFE6 warm cream page
CARD            = (250, 248, 241)     # #FAF8F1 slightly lifted surface
CARD_INSET      = (244, 241, 232)     # recessed field
INK             = (26, 24, 20)        # #1A1814 warm black
INK_SOFT        = (52, 48, 40)
SLATE           = (110, 106, 94)      # #6E6A5E warm gray
MUTED           = (168, 164, 150)
HAIR            = (210, 205, 192)     # hairline border
HAIR_SOFT       = (224, 220, 208)

SIENNA          = (184, 71, 45)       # #B8472D signal / accent
SIENNA_DEEP     = (142, 50, 30)
SIENNA_SOFT     = (240, 220, 212)

VIRIDIAN_LIGHT  = (180, 200, 188)     # top of depth gradient
VIRIDIAN        = (70, 110, 92)
VIRIDIAN_DEEP   = (31, 61, 50)        # #1F3D32 bottom of depth gradient

OCHRE           = (200, 132, 28)      # secondary accent for ticks
ROSE            = (140, 46, 46)       # stop


# ==========================================================
# MODEL WRAPPER — unchanged
# ==========================================================
class LiveLanguageModel:
    def __init__(self, model_name=MODEL_NAME):
        print(f"Loading {model_name} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.eval()

        self.num_layers = self.model.config.n_layer
        self.hidden_dim = self.model.config.n_embd
        self.sample_idx = [
            int(i * (self.hidden_dim - 1) / (SAMPLE_NODES_PER_LAYER - 1))
            for i in range(SAMPLE_NODES_PER_LAYER)
        ]

        self._layer_out = {}
        self._register_hooks()

    def _register_hooks(self):
        def make_hook(idx):
            def hook(module, inp, out):
                tensor = out[0] if isinstance(out, tuple) else out
                last_token_vec = tensor.detach()[0, -1, :]
                self._layer_out[idx] = torch.sigmoid(last_token_vec).cpu().numpy()
            return hook

        self.model.transformer.drop.register_forward_hook(make_hook(0))
        for i, block in enumerate(self.model.transformer.h):
            block.register_forward_hook(make_hook(i + 1))

    def sampled_activations(self):
        out = {}
        for layer_idx, vec in self._layer_out.items():
            out[layer_idx] = [float(vec[j % len(vec)]) for j in self.sample_idx]
        return out

    @torch.no_grad()
    def generate_stream(self, prompt, max_new_tokens, stop_flag):
        enc = self.tokenizer(prompt, return_tensors="pt")
        input_ids = enc["input_ids"]
        past = None
        current_input = input_ids
        generated_text = prompt

        for step in range(max_new_tokens):
            if stop_flag.is_set():
                break

            outputs = self.model(input_ids=current_input, past_key_values=past, use_cache=True)
            logits = outputs.logits[0, -1, :]
            past = outputs.past_key_values

            probs_full = F.softmax(logits, dim=-1)
            top_probs, top_ids = torch.topk(probs_full, TOP_K_DISPLAY)
            topk_display = [
                (self.tokenizer.decode([tid]).replace("\n", "\\n"), float(p))
                for tid, p in zip(top_ids.tolist(), top_probs.tolist())
            ]

            next_id = self._sample(logits, GEN_TEMPERATURE, GEN_TOP_K)
            token_str = self.tokenizer.decode([next_id])
            generated_text += token_str
            current_input = torch.tensor([[next_id]])

            yield {
                "step": step,
                "token_text": token_str,
                "full_text": generated_text,
                "activations": self.sampled_activations(),
                "topk": topk_display,
                "top_prob": topk_display[0][1] if topk_display else 0.0,
                "is_eos": next_id == self.tokenizer.eos_token_id,
            }

            if next_id == self.tokenizer.eos_token_id:
                break

    @staticmethod
    def _sample(logits, temperature, top_k):
        logits = logits / max(temperature, 1e-5)
        top_vals, top_idx = torch.topk(logits, top_k)
        probs = F.softmax(top_vals, dim=-1)
        choice = torch.multinomial(probs, 1).item()
        return top_idx[choice].item()


# ==========================================================
# BACKGROUND WORKER — unchanged
# ==========================================================
class GenerationWorker(threading.Thread):
    def __init__(self, model: LiveLanguageModel, prompt, event_queue):
        super().__init__(daemon=True)
        self.model = model
        self.prompt = prompt
        self.event_queue = event_queue
        self.stop_flag = threading.Event()

    def run(self):
        try:
            for event in self.model.generate_stream(self.prompt, MAX_NEW_TOKENS, self.stop_flag):
                self.event_queue.put(("token", event))
                pygame.time.wait(int(STEP_PACING_SEC * 1000))
        except Exception as e:
            self.event_queue.put(("error", str(e)))
        self.event_queue.put(("done", None))


# ==========================================================
# PULSE MATH — unchanged
# ==========================================================
def smooth_curve_points(p1, p2, segments=24):
    x1, y1 = p1
    x2, y2 = p2
    cx1, cy1 = x1 + (x2 - x1) * 0.5, y1
    cx2, cy2 = x1 + (x2 - x1) * 0.5, y2
    pts = []
    for i in range(segments + 1):
        t = i / segments
        mt = 1 - t
        x = mt**3 * x1 + 3 * mt**2 * t * cx1 + 3 * mt * t**2 * cx2 + t**3 * x2
        y = mt**3 * y1 + 3 * mt**2 * t * cy1 + 3 * mt * t**2 * cy2 + t**3 * y2
        pts.append((x, y))
    return pts


def point_on_curve(pts, t):
    idx = min(int(t * (len(pts) - 1)), len(pts) - 2)
    local_t = (t * (len(pts) - 1)) - idx
    x = pts[idx][0] + (pts[idx + 1][0] - pts[idx][0]) * local_t
    y = pts[idx][1] + (pts[idx + 1][1] - pts[idx][1]) * local_t
    return x, y


class CurvePulse:
    def __init__(self, curve_pts, delay, duration):
        self.pts = curve_pts
        self.delay, self.duration = delay, duration
        self.t = 0.0

    def update(self, dt):
        self.t += dt
        local = self.t - self.delay
        if local < 0:
            return False, None
        if local >= self.duration:
            return True, None
        return False, point_on_curve(self.pts, local / self.duration)


# ==========================================================
# DESIGN HELPERS — hairline / editorial
# ==========================================================
def lerp_color(a, b, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def draw_card(surface, rect, radius=4, inset=False):
    fill = CARD_INSET if inset else CARD
    pygame.draw.rect(surface, fill, rect, border_radius=radius)
    pygame.draw.rect(surface, HAIR, rect, width=1, border_radius=radius)


def draw_field(surface, rect, active=False, radius=3):
    pygame.draw.rect(surface, CARD_INSET, rect, border_radius=radius)
    border = SIENNA if active else HAIR
    pygame.draw.rect(surface, border, rect, width=1, border_radius=radius)


def draw_corner_ticks(surface, rect, color, length=6, inset=0):
    x0, y0 = rect.x + inset, rect.y + inset
    x1, y1 = rect.right - inset, rect.bottom - inset
    pygame.draw.line(surface, color, (x0, y0), (x0 + length, y0), 1)
    pygame.draw.line(surface, color, (x0, y0), (x0, y0 + length), 1)
    pygame.draw.line(surface, color, (x1, y0), (x1 - length, y0), 1)
    pygame.draw.line(surface, color, (x1, y0), (x1, y0 + length), 1)
    pygame.draw.line(surface, color, (x0, y1), (x0 + length, y1), 1)
    pygame.draw.line(surface, color, (x0, y1), (x0, y1 - length), 1)
    pygame.draw.line(surface, color, (x1, y1), (x1 - length, y1), 1)
    pygame.draw.line(surface, color, (x1, y1), (x1, y1 - length), 1)


def draw_button(surface, rect, label_surf, kind="primary", enabled=True, hovered=False):
    r = 3
    if kind == "primary":
        fill = SIENNA if enabled else HAIR
        pygame.draw.rect(surface, fill, rect, border_radius=r)
        if hovered and enabled:
            pygame.draw.rect(surface, SIENNA_DEEP, rect, width=1, border_radius=r)
        label_surf.set_alpha(255 if enabled else 140)
        surface.blit(label_surf, label_surf.get_rect(center=rect.center))
    elif kind == "danger":
        pygame.draw.rect(surface, CARD, rect, border_radius=r)
        border = ROSE if enabled else HAIR_SOFT
        pygame.draw.rect(surface, border, rect, width=1, border_radius=r)
        label_surf.set_alpha(255 if enabled else 140)
        surface.blit(label_surf, label_surf.get_rect(center=rect.center))


def draw_section_header(surface, x, y, number, title, subtitle, font_num, font_title, font_sub, width=None):
    num_surf = font_num.render(number, True, SIENNA)
    surface.blit(num_surf, (x, y))

    title_surf = font_title.render(title, True, INK)
    surface.blit(title_surf, (x + num_surf.get_width() + 10, y))

    sub_x = x + num_surf.get_width() + 10 + title_surf.get_width() + 12
    sub_surf = font_sub.render(subtitle, True, SLATE)
    surface.blit(sub_surf, (sub_x, y + 3))

    rule_y = y + title_surf.get_height() + 6
    rule_w = width if width else title_surf.get_width() + num_surf.get_width() + 10
    pygame.draw.line(surface, HAIR, (x, rule_y), (x + rule_w, rule_y), 1)
    return rule_y + 8  # Return Y strictly below header


# ==========================================================
# UI
# ==========================================================
class SignalPathUI:
    FONT_NAMES = "segoeui,helvetica neue,helvetica,arial,sans-serif"
    MONO_NAMES = "consolas,menlo,dejavusansmono,monospace"
    SERIF_NAMES = "georgia,times new roman,serif"

    def __init__(self, model: LiveLanguageModel):
        pygame.init()
        pygame.font.init()
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("Signal Path — Live Language Model Visualizer")
        self.clock = pygame.time.Clock()

        self.font_micro   = pygame.font.SysFont(self.FONT_NAMES, 10)
        self.font_body    = pygame.font.SysFont(self.FONT_NAMES, 14)
        self.font_body_m  = pygame.font.SysFont(self.FONT_NAMES, 14, bold=True)
        self.font_title   = pygame.font.SysFont(self.FONT_NAMES, 26, bold=True)
        self.font_section = pygame.font.SysFont(self.FONT_NAMES, 13, bold=True)
        self.font_num     = pygame.font.SysFont(self.MONO_NAMES, 13, bold=True)

        self.font_mono_xs = pygame.font.SysFont(self.MONO_NAMES, 10)
        self.font_mono_s  = pygame.font.SysFont(self.MONO_NAMES, 11)
        self.font_mono    = pygame.font.SysFont(self.MONO_NAMES, 12)
        self.font_mono_lg = pygame.font.SysFont(self.MONO_NAMES, 30, bold=True)

        self.font_serif   = pygame.font.SysFont(self.SERIF_NAMES, 13)

        self.model = model
        self.event_queue = queue.Queue()
        self.worker = None

        self.prompt_text = "The future of artificial intelligence is"
        self.generated_text = ""
        self.input_active = False
        self.generating = False
        self.hover_gen = False
        self.hover_stop = False

        self.node_positions = []
        self.node_activations = []
        self.display_activations = []
        self.curves = {}
        self.pulses = []
        self.topk = []
        self.trace_history = [0.0] * 140
        self.last_token = ""
        self.status = "idle"
        self.frame_count = 0

        self.num_columns = self.model.num_layers + 1
        self._layout()

    def _layout(self):
        page_margin = 32
        gap = 24

        # 1. Nameplate (Height: 88)
        self.nameplate_rect = pygame.Rect(page_margin, page_margin, WINDOW_WIDTH - page_margin * 2, 88)
        
        # 2. Input Strip (Height: 64) - strict alignment grid
        self.input_rect = pygame.Rect(page_margin, self.nameplate_rect.bottom + 16,
                                      WINDOW_WIDTH - page_margin * 2, 64)
        
        btn_w, btn_h = 110, 34
        btn_y = self.input_rect.y + 15  # Vertically centered (64-34=30 / 2 = 15)
        self.stop_btn_rect = pygame.Rect(self.input_rect.right - 24 - btn_w, btn_y, btn_w, btn_h)
        self.gen_btn_rect = pygame.Rect(self.stop_btn_rect.x - 12 - btn_w, btn_y, btn_w, btn_h)
        self.input_box_rect = pygame.Rect(self.input_rect.x + 140, btn_y, 
                                          self.gen_btn_rect.x - 24 - (self.input_rect.x + 140), btn_h)

        # 3. Stage Panels (Graph + Scope)
        stage_top = self.input_rect.bottom + gap
        stage_bottom = WINDOW_HEIGHT - page_margin
        scope_w = 380

        self.graph_card_rect = pygame.Rect(
            page_margin, stage_top,
            WINDOW_WIDTH - page_margin * 2 - scope_w - gap, stage_bottom - stage_top
        )
        self.scope_card_rect = pygame.Rect(
            self.graph_card_rect.right + gap, stage_top, scope_w, stage_bottom - stage_top
        )

        # 4. Graph Node Grid (Dynamically calculated to match exact bounds)
        pad_x, pad_top, pad_bottom = 90, 96, 90
        usable_w = self.graph_card_rect.width - pad_x * 2
        usable_h = self.graph_card_rect.height - pad_top - pad_bottom
        col_spacing = usable_w / max(self.num_columns - 1, 1)
        self.layer_card_w = min(col_spacing * 0.58, 80)

        self.node_positions = []
        self.node_activations = []
        self.display_activations = []
        for col in range(self.num_columns):
            n = SAMPLE_NODES_PER_LAYER
            row_spacing = usable_h / max(n - 1, 1)
            col_positions = []
            for row in range(n):
                x = self.graph_card_rect.x + pad_x + col * col_spacing
                y = self.graph_card_rect.y + pad_top + row * row_spacing
                col_positions.append((x, y))
            self.node_positions.append(col_positions)
            self.node_activations.append([0.0] * n)
            self.display_activations.append([0.0] * n)

        self.curves = {}
        sample_rows = list(range(0, SAMPLE_NODES_PER_LAYER, max(SAMPLE_NODES_PER_LAYER // 5, 1)))
        for col in range(self.num_columns - 1):
            for r1 in sample_rows:
                for r2 in sample_rows:
                    p1 = self.node_positions[col][r1]
                    p2 = self.node_positions[col + 1][r2]
                    self.curves[(col, r1, r2)] = smooth_curve_points(p1, p2)

    def _depth_color(self, col):
        if col == 0: return SIENNA
        t = (col - 1) / max(self.num_columns - 2, 1)
        return lerp_color(VIRIDIAN_LIGHT, VIRIDIAN_DEEP, t)

    # ---------------- generation control ----------------
    def start_generation(self):
        if self.generating: return
        self.generated_text = self.prompt_text
        self.last_token = ""
        self.pulses = []
        self.status = "running"
        self.generating = True
        self.worker = GenerationWorker(self.model, self.prompt_text, self.event_queue)
        self.worker.start()

    def stop_generation(self):
        if self.worker:
            self.worker.stop_flag.set()
        self.generating = False
        self.status = "halted"

    def _handle_event_queue(self):
        try:
            while True:
                kind, payload = self.event_queue.get_nowait()
                if kind == "token":
                    self._apply_token_event(payload)
                elif kind == "error":
                    self.status = f"err: {payload}"
                    self.generating = False
                elif kind == "done":
                    self.generating = False
                    if self.status != "halted":
                        self.status = "complete"
        except queue.Empty:
            pass

    def _apply_token_event(self, event):
        self.generated_text = event["full_text"]
        self.last_token = event["token_text"]
        self.topk = event["topk"]
        self.trace_history.append(event["top_prob"])
        if len(self.trace_history) > 140:
            self.trace_history.pop(0)
        acts = event["activations"]
        for col in range(self.num_columns):
            if col in acts:
                self.node_activations[col] = acts[col]
        self.pulses.extend(self._spawn_pulses())

    def _spawn_pulses(self):
        pulses = []
        for col in range(self.num_columns - 1):
            delay = col * 0.12
            for key, pts in self.curves.items():
                if key[0] != col: continue
                pulses.append(CurvePulse(pts, delay + (key[1] * 0.01), 0.34))
        return pulses

    # ---------------- drawing ----------------
    def draw_background(self):
        self.screen.fill(PAPER)
        pygame.draw.line(self.screen, HAIR_SOFT, (0, 0), (WINDOW_WIDTH, 0), 1)

    def draw_nameplate(self):
        rect = self.nameplate_rect
        draw_card(self.screen, rect, radius=4)
        draw_corner_ticks(self.screen, rect, MUTED, length=5, inset=4)

        title = self.font_title.render("Signal Path", True, INK)
        self.screen.blit(title, (rect.x + 24, rect.y + 16))

        sub = self.font_serif.render("a live visualizer of how a language model chooses its next word", True, SLATE)
        self.screen.blit(sub, (rect.x + 24, rect.y + 50))

        dot_x = rect.x + 24 + sub.get_width() + 18
        dot_y = rect.y + 58
        dot_color = SIENNA if self.generating else (VIRIDIAN if self.status == "complete" else MUTED)
        pygame.draw.circle(self.screen, dot_color, (dot_x, dot_y), 4)
        status_txt = "RUNNING" if self.generating else self.status.upper()
        st = self.font_mono_s.render(status_txt, True, SLATE)
        self.screen.blit(st, (dot_x + 10, dot_y - 6))

        spec_x = rect.right - 280
        spec_y = rect.y + 20
        specs = [
            ("MODEL",  MODEL_NAME),
            ("DEPTH",  f"{self.model.num_layers} blocks"),
            ("WIDTH",  f"{self.model.hidden_dim} \u2192 {SAMPLE_NODES_PER_LAYER} sampled"),
            ("STEP",   f"{MAX_NEW_TOKENS} max tokens"),
        ]
        for i, (k, v) in enumerate(specs):
            y = spec_y + i * 15
            self.screen.blit(self.font_mono_xs.render(k, True, MUTED), (spec_x, y))
            self.screen.blit(self.font_mono_s.render(v, True, INK_SOFT), (spec_x + 64, y))

        pygame.draw.line(self.screen, SIENNA, (rect.x + 24, rect.bottom - 6),
                         (rect.x + 64, rect.bottom - 6), 2)

    def draw_input_strip(self):
        rect = self.input_rect
        draw_card(self.screen, rect, radius=4)

        # Strictly vertically centered text
        center_y = rect.y + 24
        num = self.font_num.render("01", True, SIENNA)
        self.screen.blit(num, (rect.x + 20, center_y))
        lbl = self.font_section.render("PROMPT", True, INK)
        self.screen.blit(lbl, (rect.x + 20 + num.get_width() + 8, center_y + 1))

        draw_field(self.screen, self.input_box_rect, active=self.input_active)
        txt = self.font_body.render(self.prompt_text, True, INK)
        self.screen.blit(txt, (self.input_box_rect.x + 12, self.input_box_rect.y + 9))
        
        if self.input_active and (self.frame_count // 30) % 2 == 0:
            caret_x = self.input_box_rect.x + 12 + txt.get_width() + 1
            pygame.draw.line(self.screen, INK, (caret_x, self.input_box_rect.y + 8),
                             (caret_x, self.input_box_rect.y + 24), 1)

        gen_label = self.font_body_m.render("Generate", True, (250, 248, 241))
        draw_button(self.screen, self.gen_btn_rect, gen_label,
                    kind="primary", enabled=not self.generating, hovered=self.hover_gen)

        stop_label = self.font_body_m.render("Halt", True, ROSE if self.generating else MUTED)
        draw_button(self.screen, self.stop_btn_rect, stop_label,
                    kind="danger", enabled=self.generating, hovered=self.hover_stop)

    def draw_graph_panel(self):
        draw_card(self.screen, self.graph_card_rect, radius=4)

        # Header precisely defines the start Y
        y = self.graph_card_rect.y + 20
        y = draw_section_header(
            self.screen,
            self.graph_card_rect.x + 24, y,
            "02", "Forward pass",
            "token \u2192 embedding \u2192 transformer blocks \u2192 logits",
            self.font_num, self.font_section, self.font_mono_s,
            width=self.graph_card_rect.width - 48
        )

        # Legend (aligned to header)
        leg_y = self.graph_card_rect.y + 22
        leg_x = self.graph_card_rect.right - 220
        pygame.draw.rect(self.screen, SIENNA, pygame.Rect(leg_x, leg_y + 2, 8, 8))
        self.screen.blit(self.font_mono_xs.render("input", True, SLATE), (leg_x + 14, leg_y + 1))
        pygame.draw.rect(self.screen, VIRIDIAN_DEEP, pygame.Rect(leg_x + 70, leg_y + 2, 8, 8))
        self.screen.blit(self.font_mono_xs.render("deeper blocks", True, SLATE), (leg_x + 84, leg_y + 1))

        # Y-axis perfectly aligned with top/bottom nodes
        axis_x = self.graph_card_rect.x + 48
        axis_top = self.node_positions[0][0][1]
        axis_bot = self.node_positions[0][-1][1]
        
        pygame.draw.line(self.screen, HAIR, (axis_x, axis_top), (axis_x, axis_bot), 1)
        for v, label in [(0.0, "0.0"), (0.5, "0.5"), (1.0, "1.0")]:
            ty = axis_bot - v * (axis_bot - axis_top)
            pygame.draw.line(self.screen, HAIR, (axis_x - 4, ty), (axis_x, ty), 1)
            self.screen.blit(self.font_mono_xs.render(label, True, MUTED), (axis_x - 28, ty - 5))
        
        ax_lbl = self.font_mono_xs.render("ACTIVATION", True, MUTED)
        self.screen.blit(ax_lbl, (axis_x - 34, axis_top - 18))

        # Curves
        curve_surf = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
        for (col, r1, r2), pts in self.curves.items():
            act = self.display_activations[col][r1] if col < len(self.display_activations) else 0
            base = self._depth_color(col)
            alpha = int(30 + act * 120)
            pygame.draw.aalines(curve_surf, (*base, alpha), False, pts)
        self.screen.blit(curve_surf, (0, 0))

        # Pulses
        remaining = []
        for p in self.pulses:
            done, pos = p.update(1 / FPS)
            if not done:
                remaining.append(p)
                if pos:
                    tail_t = max(0.0, (p.t - p.delay) / p.duration - 0.08)
                    if tail_t > 0:
                        tx, ty = point_on_curve(p.pts, tail_t)
                        pygame.draw.circle(self.screen, SIENNA_SOFT, (int(tx), int(ty)), 4)
                    pygame.draw.circle(self.screen, SIENNA, (int(pos[0]), int(pos[1])), 4)
                    pygame.draw.circle(self.screen, SIENNA_DEEP, (int(pos[0]), int(pos[1])), 4, 1)
        self.pulses = remaining

        # Layer cards (sized to node bounds exactly)
        for col in range(self.num_columns):
            xs = [p[0] for p in self.node_positions[col]]
            ys = [p[1] for p in self.node_positions[col]]
            card_rect = pygame.Rect(
                int(xs[0] - self.layer_card_w / 2), int(min(ys) - 26),
                int(self.layer_card_w), int(max(ys) - min(ys) + 52)
            )
            base = self._depth_color(col)
            mean_act = sum(self.display_activations[col]) / max(len(self.display_activations[col]), 1)
            wash = lerp_color(CARD, base, 0.05 + min(mean_act, 1.0) * 0.12)
            pygame.draw.rect(self.screen, wash, card_rect, border_radius=2)
            pygame.draw.rect(self.screen, lerp_color(HAIR, base, 0.3), card_rect, width=1, border_radius=2)
            draw_corner_ticks(self.screen, card_rect, lerp_color(HAIR, base, 0.5), length=4, inset=0)

            label = "EMB" if col == 0 else f"B{col:02d}"
            surf = self.font_mono_s.render(label, True, lerp_color(INK_SOFT, base, 0.3))
            self.screen.blit(surf, (card_rect.centerx - surf.get_width() // 2, card_rect.y - 18))

            dim = self.font_mono_xs.render(f"n={SAMPLE_NODES_PER_LAYER}", True, MUTED)
            self.screen.blit(dim, (card_rect.centerx - dim.get_width() // 2, card_rect.bottom + 6))

        # Nodes
        for col in range(self.num_columns):
            base = self._depth_color(col)
            for row in range(SAMPLE_NODES_PER_LAYER):
                target = self.node_activations[col][row]
                cur = self.display_activations[col][row]
                cur += (target - cur) * 0.15
                self.display_activations[col][row] = cur

                pos = self.node_positions[col][row]
                fill = lerp_color(CARD, base, cur)
                border = lerp_color(HAIR, base, min(cur * 1.3 + 0.2, 1.0))

                pygame.draw.circle(self.screen, fill, (int(pos[0]), int(pos[1])), 5)
                pygame.draw.circle(self.screen, border, (int(pos[0]), int(pos[1])), 5, 1)

        # Bottom note (spaced safely below dimension labels)
        note = self.font_serif.render(
            "each generated token is appended to the prompt and re-fed \u2014 the autoregressive loop",
            True, SLATE)
        self.screen.blit(note, (self.graph_card_rect.x + 24, self.graph_card_rect.bottom - 24))

    def draw_scope_panel(self):
        r = self.scope_card_rect
        draw_card(self.screen, r, radius=4)

        # Strict vertical rhythm
        y = r.y + 20
        y = draw_section_header(
            self.screen, r.x + 24, y,
            "03", "Next token", "live readout of the model's prediction",
            self.font_num, self.font_section, self.font_mono_s,
            width=r.width - 48
        )
        
        # 03.1 Selected Token
        y += 12
        self.screen.blit(self.font_mono_xs.render("FIG. 03.1 \u2014 SELECTED", True, MUTED), (r.x + 24, y))
        y += 16
        tok_display = self.last_token.strip() if self.last_token.strip() else "\u2014"
        last_tok_surf = self.font_mono_lg.render(f"\u2039  {tok_display}  \u203a", True, SIENNA)
        self.screen.blit(last_tok_surf, (r.x + 24, y))
        y += 44

        pygame.draw.line(self.screen, HAIR_SOFT, (r.x + 24, y), (r.right - 24, y), 1)
        y += 16

        # 03.2 Candidates
        self.screen.blit(self.font_mono_xs.render("FIG. 03.2 \u2014 CANDIDATES  (TOP-8)", True, MUTED), (r.x + 24, y))
        y += 20
        
        max_bar_w = r.width - 48 - 90  # Leaves exactly enough room for percentages
        for i, (tok, prob) in enumerate(self.topk):
            idx_surf = self.font_mono_xs.render(f"{i+1:02d}", True, MUTED)
            self.screen.blit(idx_surf, (r.x + 24, y + 4))
            
            tok_surf = self.font_mono_s.render(f"{tok!r}", True, INK if i == 0 else INK_SOFT)
            self.screen.blit(tok_surf, (r.x + 50, y + 4))
            
            bar_x = r.x + 110
            bar_w = max(int(max_bar_w * prob), 2)
            bar_color = SIENNA if i == 0 else lerp_color(HAIR, VIRIDIAN, 0.6)
            pygame.draw.rect(self.screen, bar_color, pygame.Rect(bar_x, y + 9, bar_w, 4))
            
            pct = self.font_mono_s.render(f"{prob*100:5.1f}%", True, SLATE)
            self.screen.blit(pct, (r.right - 24 - pct.get_width(), y + 4))
            y += 22
            
        y += 12
        pygame.draw.line(self.screen, HAIR_SOFT, (r.x + 24, y), (r.right - 24, y), 1)
        y += 16

        # 03.3 Confidence trace
        self.screen.blit(self.font_mono_xs.render("FIG. 03.3 \u2014 TOP-1 CONFIDENCE OVER TIME", True, MUTED), (r.x + 24, y))
        y += 18
        trace_rect = pygame.Rect(r.x + 24, y, r.width - 48, 68)
        pygame.draw.rect(self.screen, CARD_INSET, trace_rect, border_radius=2)
        pygame.draw.rect(self.screen, HAIR, trace_rect, width=1, border_radius=2)
        
        for v, label in [(0.0, "0"), (0.5, ".5"), (1.0, "1")]:
            ty = trace_rect.bottom - 6 - v * (trace_rect.height - 12)
            pygame.draw.line(self.screen, HAIR_SOFT, (trace_rect.x, ty), (trace_rect.right, ty), 1)
            ts = self.font_mono_xs.render(label, True, MUTED)
            self.screen.blit(ts, (trace_rect.x - 12, ty - 5))
            
        pts = []
        n = len(self.trace_history)
        for i, v in enumerate(self.trace_history):
            x = trace_rect.x + 6 + (i / max(n - 1, 1)) * (trace_rect.width - 12)
            yy = trace_rect.bottom - 6 - v * (trace_rect.height - 12)
            pts.append((x, yy))
        if len(pts) > 1:
            pygame.draw.aalines(self.screen, SIENNA, False, pts)
        if pts:
            last = pts[-1]
            pygame.draw.circle(self.screen, SIENNA, (int(last[0]), int(last[1])), 3)
            pygame.draw.circle(self.screen, CARD, (int(last[0]), int(last[1])), 3, 1)
        y = trace_rect.bottom + 16

        pygame.draw.line(self.screen, HAIR_SOFT, (r.x + 24, y), (r.right - 24, y), 1)
        y += 16

        # 03.4 Generated Sequence
        self.screen.blit(self.font_mono_xs.render("FIG. 03.4 \u2014 GENERATED SEQUENCE", True, MUTED), (r.x + 24, y))
        y += 18
        text_area = pygame.Rect(r.x + 24, y, r.width - 48, r.bottom - y - 20)
        pygame.draw.rect(self.screen, CARD_INSET, text_area, border_radius=2)
        pygame.draw.rect(self.screen, HAIR, text_area, width=1, border_radius=2)
        self._draw_wrapped_text(self.generated_text, text_area)

    def _draw_wrapped_text(self, text, rect):
        words = text.replace("\n", " \n ").split(" ")
        lines, cur = [], ""
        for w in words:
            test = (cur + " " + w).strip()
            if self.font_body.size(test)[0] > rect.width - 24:
                lines.append(cur)
                cur = w
            else:
                cur = test
        if cur:
            lines.append(cur)
            
        max_lines = rect.height // 20
        lines = lines[-max_lines:]
        y = rect.y + 12
        for i, line in enumerate(lines):
            color = INK if i == len(lines) - 1 else INK_SOFT
            surf = self.font_body.render(line, True, color)
            self.screen.blit(surf, (rect.x + 12, y))
            y += 20

    # ---------------- main loop ----------------
    def run(self):
        running = True
        while running:
            dt = self.clock.tick(FPS) / 1000.0
            self.frame_count += 1
            self._handle_event_queue()

            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False
                elif ev.type == pygame.MOUSEBUTTONDOWN:
                    if self.input_box_rect.collidepoint(ev.pos):
                        self.input_active = True
                    else:
                        self.input_active = False
                    if self.gen_btn_rect.collidepoint(ev.pos):
                        self.start_generation()
                    if self.stop_btn_rect.collidepoint(ev.pos):
                        self.stop_generation()
                elif ev.type == pygame.MOUSEMOTION:
                    self.hover_gen = self.gen_btn_rect.collidepoint(ev.pos) and not self.generating
                    self.hover_stop = self.stop_btn_rect.collidepoint(ev.pos) and self.generating
                elif ev.type == pygame.KEYDOWN and self.input_active and not self.generating:
                    if ev.key == pygame.K_RETURN:
                        self.start_generation()
                    elif ev.key == pygame.K_BACKSPACE:
                        self.prompt_text = self.prompt_text[:-1]
                    else:
                        self.prompt_text += ev.unicode

            self.draw_background()
            self.draw_nameplate()
            self.draw_input_strip()
            self.draw_graph_panel()
            self.draw_scope_panel()
            pygame.display.flip()

        if self.worker:
            self.worker.stop_flag.set()
        pygame.quit()
        sys.exit()


if __name__ == "__main__":
    lm = LiveLanguageModel(MODEL_NAME)
    app = SignalPathUI(lm)
    app.run()