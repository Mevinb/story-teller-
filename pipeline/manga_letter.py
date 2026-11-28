"""Manga page assembly and lettering with Pillow.

Panels are pasted into their page rectangles, then speech and thought balloons,
narration boxes and SFX are drawn on top. A line's ``pos`` (balloon centre as
fractions of its panel) wins; otherwise balloons flow in reading order from the
panel's top corner and SFX sit in the lower half.
"""
import io
import os

from PIL import Image, ImageDraw, ImageFont, ImageOps

FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
)
BLACK, WHITE = (0, 0, 0), (255, 255, 255)


def _rgb(image):
    if image.mode in ("RGBA", "LA", "P"):
        image = image.convert("RGBA")
        background = Image.new("RGBA", image.size, WHITE + (255,))
        return Image.alpha_composite(background, image).convert("RGB")
    return image.convert("RGB")


def compose(size, border, rects, sources):
    """Page canvas from per-panel sources: (path, None) is fitted into the panel, (path, rect) is cropped
    from a full page render at that rectangle."""
    canvas = Image.new("RGB", size, WHITE)
    draw = ImageDraw.Draw(canvas)
    opened = {}
    for (x, y, w, h), (path, crop) in zip(rects, sources):
        if path not in opened:
            with Image.open(path) as image:
                opened[path] = _rgb(image)
        image = opened[path]
        if crop:
            canvas.paste(image.crop((crop[0], crop[1], crop[0] + crop[2], crop[1] + crop[3])), (x, y))
            continue
        if border:
            draw.rectangle((x, y, x + w - 1, y + h - 1), fill=BLACK)
        inner = (max(1, w - 2 * border), max(1, h - 2 * border))
        canvas.paste(ImageOps.fit(image, inner, Image.Resampling.LANCZOS), (x + border, y + border))
    return canvas


def font_path(style):
    """(path or None, warning) for the lettering font."""
    custom = style.get("letter_font") or ""
    if custom:
        try:
            ImageFont.truetype(custom, 12)
            return custom, ""
        except OSError:
            pass
    path = next((p for p in FONT_CANDIDATES if os.path.isfile(p)), None)
    return path, f"Lettering font '{custom}' could not be loaded; using the default font." if custom else ""


def _font(path, size):
    return ImageFont.truetype(path, size) if path else ImageFont.load_default(size)


def _wrap(draw, text, font, width):
    lines, current = [], ""
    for word in text.split():
        trial = f"{current} {word}".strip()
        if current and draw.textlength(trial, font=font) > width:
            lines.append(current)
            current = word
        else:
            current = trial
    return "\n".join(lines + [current])


class _Line:
    """One lettered element measured for its panel."""

    def __init__(self, draw, line, path, base, inner):
        self.kind, self.pos = line["type"], line.get("pos")
        _, _, width, height = inner
        size = max(base * 2, min(base * 5, round(min(width, height) * 0.12))) if self.kind == "sfx" else base
        for _ in range(5):
            self.font = _font(path, size)
            self.spacing = round(size * 0.2)
            if self.kind == "sfx":
                self.text = line["text"]
            else:
                # Aim for a text block about three times as wide as tall, within the panel's share.
                block = (draw.textlength(line["text"], font=self.font) * size * 4) ** 0.5
                self.text = _wrap(draw, line["text"], self.font, max(size * 5, min(block, width * 0.42, size * 12)))
            left, top, right, bottom = draw.multiline_textbbox((0, 0), self.text, font=self.font, spacing=self.spacing,
                                                               align="center", stroke_width=self._stroke(size))
            text_w, text_h = right - left, bottom - top
            pad = round(size * 0.6)
            if self.kind in ("speech", "thought"):
                self.w = round(text_w * 1.3) + 2 * pad
                self.h = max(round(text_h * 1.4) + 2 * pad, round(self.w * 0.5))
            elif self.kind == "narration":
                self.w, self.h = text_w + 2 * pad, text_h + 2 * pad
            else:
                self.w, self.h = text_w + pad, text_h + pad
            if self.w <= width * 0.95 and self.h <= height * 0.7:
                break
            size = max(8, round(size * 0.82))
        self.size = size

    def _stroke(self, size):
        return max(2, round(size * 0.12)) if self.kind == "sfx" else 0


def _clamp(value, low, high):
    return max(low, min(value, high))


def _layout(lines, inner, reading):
    """Top-left corner per line: given positions win; captions take the top reading corner,
    then balloons flow in reading order."""
    x0, y0, width, height = inner
    margin = round(min(width, height) * 0.04)
    boxes = {}
    cursor, row_y, row_h, in_row = None, y0 + margin, 0, 0
    for i in sorted(range(len(lines)), key=lambda i: lines[i].kind != "narration"):
        line = lines[i]
        if line.pos:
            left = round(x0 + line.pos[0] * width - line.w / 2)
            top = round(y0 + line.pos[1] * height - line.h / 2)
        elif line.kind == "sfx":
            left = round(x0 + width * (0.35 if reading == "rtl" else 0.65) - line.w / 2)
            top = round(y0 + height * 0.72 - line.h / 2)
        else:
            if cursor is None:
                cursor = x0 + width - margin if reading == "rtl" else x0 + margin
            left = cursor - line.w if reading == "rtl" else cursor
            if in_row and (left < x0 + margin if reading == "rtl" else left + line.w > x0 + width - margin):
                row_y, row_h, in_row = row_y + row_h + margin // 2, 0, 0
                cursor = x0 + width - margin if reading == "rtl" else x0 + margin
                left = cursor - line.w if reading == "rtl" else cursor
            top = row_y + in_row * margin
            cursor = left - margin // 2 if reading == "rtl" else left + line.w + margin // 2
            row_h, in_row = max(row_h, line.h + in_row * margin), in_row + 1
        boxes[i] = (_clamp(left, x0, x0 + width - line.w), _clamp(top, y0, y0 + height - line.h))
    return [boxes[i] for i in range(len(lines))]


def _balloon(draw, line, box, inner):
    x, y = box
    x0, y0, width, height = inner
    stroke = max(2, round(line.size * 0.1))
    shape = (x, y, x + line.w, y + line.h)
    cx, cy = x + line.w / 2, y + line.h / 2
    if line.kind == "narration":
        draw.rectangle(shape, fill=WHITE, outline=BLACK, width=stroke)
        return
    down = y + line.h + line.size * 1.4 <= y0 + height
    edge = cy + (line.h * 0.35 if down else -line.h * 0.35)
    tip = (cx + (x0 + width / 2 - cx) * 0.25, (y + line.h + line.size * 1.3) if down else (y - line.size * 1.3))
    base = [(cx - line.w * 0.08, edge), (cx + line.w * 0.08, edge)]
    grown = (shape[0] - stroke, shape[1] - stroke, shape[2] + stroke, shape[3] + stroke)
    if line.kind == "speech":
        draw.ellipse(grown, fill=BLACK)
        draw.polygon(base + [tip], fill=BLACK, outline=BLACK, width=stroke * 2)
        draw.ellipse(shape, fill=WHITE)
        draw.polygon(base + [tip], fill=WHITE)
        return
    draw.ellipse(shape, fill=WHITE, outline=BLACK, width=stroke)
    for share, radius in ((0.45, line.size * 0.32), (0.85, line.size * 0.2)):
        px = cx + (tip[0] - cx) * share
        py = edge + (tip[1] - edge) * share + (line.h * 0.15 if down else -line.h * 0.15)
        draw.ellipse((px - radius, py - radius, px + radius, py + radius), fill=WHITE, outline=BLACK, width=stroke)


def _sfx(canvas, line, box):
    stroke = line._stroke(line.size)
    layer = Image.new("RGBA", (line.w, line.h), (0, 0, 0, 0))
    ImageDraw.Draw(layer).multiline_text((line.w / 2, line.h / 2), line.text, font=line.font, fill=BLACK, anchor="mm",
                                         align="center", spacing=line.spacing, stroke_width=stroke, stroke_fill=WHITE)
    rotated = layer.rotate(8, resample=Image.Resampling.BICUBIC, expand=True)
    canvas.paste(rotated, (box[0] - (rotated.width - line.w) // 2, box[1] - (rotated.height - line.h) // 2), rotated)


def letter(canvas, panels, inner_rects, style):
    """Draw every panel's dialogue onto ``canvas`` in place.

    Returns (bubbles, warnings); bubbles carry page-fraction boxes for the editor.
    """
    path, warning = font_path(style)
    draw = ImageDraw.Draw(canvas)
    base = max(10, round(canvas.width * 0.017 * style.get("letter_size", 1.0)))
    bubbles = []
    for p, (panel, inner) in enumerate(zip(panels, inner_rects)):
        lines = [_Line(draw, line, path, base, inner) for line in panel.get("dialogue") or []]
        for j, (line, box) in enumerate(zip(lines, _layout(lines, inner, style["reading"]))):
            if line.kind == "sfx":
                _sfx(canvas, line, box)
            else:
                _balloon(draw, line, box, inner)
                draw.multiline_text((box[0] + line.w / 2, box[1] + line.h / 2), line.text, font=line.font, fill=BLACK,
                                    anchor="mm", align="center", spacing=line.spacing)
            bubbles.append({"panel": p + 1, "line": j, "type": line.kind,
                            "x": round(box[0] / canvas.width, 4), "y": round(box[1] / canvas.height, 4),
                            "w": round(line.w / canvas.width, 4), "h": round(line.h / canvas.height, 4)})
    return bubbles, [warning] if warning else []


def png(image):
    buffer = io.BytesIO()
    image.save(buffer, "PNG", optimize=True)
    return buffer.getvalue()
