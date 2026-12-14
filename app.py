import base64
import io
import os
import time
from typing import List

from flask import Flask, render_template, request
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFont, ImageOps
from pydantic import BaseModel, Field

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024  # фото до 15 МБ

# Ключ береться зі змінної середовища GEMINI_API_KEY
client = genai.Client(
    api_key=os.environ.get("GEMINI_API_KEY"),
    http_options=types.HttpOptions(timeout=60000),  # фото аналізується довше, ніж текст
)

# Основна модель і запасні (якщо основна перевантажена)
MODELS = ["gemini-3.7-flash", "gemini-3.5-flash", "gemini-3.8-flash"]

MAX_SIDE = 1600  # великі фото зменшуємо: швидше і менше токенів
BOX_COLORS = ["#E53935", "#FB8C00", "#FDD835", "#43A047", "#1E88E5", "#8E24AA"]


# ---------- Структура відповіді, яку ми вимагаємо від Gemini ----------

class Damage(BaseModel):
    part: str = Field(description="Назва деталі українською, напр. 'Передній бампер'")
    damage_type: str = Field(description="Тип пошкодження: подряпина, вм'ятина, тріщина, розрив, відсутня деталь тощо")
    severity: str = Field(description="Тяжкість: легке, середнє або важке")
    action: str = Field(description="Що робити: фарбування, ремонт або заміна")
    part_price_min: int = Field(description="Мінімальна ціна запчастини в гривнях (0, якщо заміна не потрібна)")
    part_price_max: int = Field(description="Максимальна ціна запчастини в гривнях (0, якщо заміна не потрібна)")
    labor_price_min: int = Field(description="Мінімальна вартість робіт (зняття/встановлення, ремонт, фарбування) в гривнях")
    labor_price_max: int = Field(description="Максимальна вартість робіт в гривнях")
    box_2d: List[int] = Field(description="Рамка пошкодження [ymin, xmin, ymax, xmax], координати 0-1000")


class Assessment(BaseModel):
    is_car: bool = Field(description="Чи є на фото автомобіль")
    make: str = Field(description="Марка авто або 'Невідомо'")
    model: str = Field(description="Модель авто або 'Невідомо'")
    years: str = Field(description="Орієнтовні роки випуску, напр. '2018-2021'")
    car_class: str = Field(description="Клас: бюджетний, середній або преміум")
    overall_severity: str = Field(description="Загальна тяжкість: легке, середнє або важке")
    damages: List[Damage]
    comment: str = Field(description="Короткий висновок і що варто перевірити на СТО (приховані пошкодження)")


PROMPT = """Ти — експерт з оцінки пошкоджень автомобілів після ДТП в Україні.
Проаналізуй фото:
1. Визнач марку, модель, орієнтовні роки випуску і клас авто.
2. Знайди всі видимі пошкодження. Для кожного вкажи деталь, тип пошкодження,
   тяжкість і дію (фарбування, ремонт або заміна).
3. Для кожного пошкодження оціни вартість у гривнях за цінами українських СТО
   та магазинів запчастин для цієї марки й моделі: окремо запчастину
   (0, якщо заміна не потрібна) і роботу, як діапазон від-до.
4. Для кожного пошкодження дай рамку box_2d = [ymin, xmin, ymax, xmax] у координатах 0-1000.
Якщо на фото немає автомобіля, постав is_car = false і порожній список damages.
Не вигадуй пошкоджень, яких не видно на фото."""


# ---------- Робота з фото ----------

def prepare_image(file_storage):
    """Відкриває фото, повертає за EXIF, зменшує і перетворює в JPEG."""
    img = Image.open(file_storage.stream)
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return img, buf.getvalue()


def draw_boxes(img, damages):
    """Малює пронумеровані рамки на пошкодженнях."""
    img = img.copy()
    draw = ImageDraw.Draw(img)
    w, h = img.size
    line = max(3, w // 300)
    font = ImageFont.load_default(size=max(18, w // 40))
    for i, d in enumerate(damages, start=1):
        if len(d.box_2d) != 4:
            continue
        ymin, xmin, ymax, xmax = [min(max(v, 0), 1000) for v in d.box_2d]
        box = (xmin / 1000 * w, ymin / 1000 * h, xmax / 1000 * w, ymax / 1000 * h)
        color = BOX_COLORS[(i - 1) % len(BOX_COLORS)]
        draw.rectangle(box, outline=color, width=line)
        label = str(i)
        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        lx, ly = box[0], max(box[1] - th - 12, 0)
        draw.rectangle((lx, ly, lx + tw + 14, ly + th + 12), fill=color)
        draw.text((lx + 7, ly + 6 - tb[1]), label, fill="white", font=font)
    return img


def to_data_url(img):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# ---------- Запит до Gemini ----------

def ask_gemini(jpeg_bytes):
    """Пробує кожну модель по 2 рази. Повертає (Assessment, помилка)."""
    last_error = None
    for model in MODELS:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=[
                        types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"),
                        PROMPT,
                    ],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=Assessment,
                    ),
                )
                result = response.parsed or Assessment.model_validate_json(response.text)
                usage = response.usage_metadata
                if usage:
                    print(f"[{model}] токени: вхід {usage.prompt_token_count}, вихід {usage.candidates_token_count}")
                return result, None
            except Exception as e:
                last_error = e
                print(f"[{model}] спроба {attempt + 1} не вдалася: {e}")
                time.sleep(2)
    return None, f"Помилка при зверненні до Gemini API: {last_error}"


# ---------- Кошторис рахує наш код ----------

def build_estimate(assessment):
    rows = []
    total = {"part_min": 0, "part_max": 0, "labor_min": 0, "labor_max": 0}
    for i, d in enumerate(assessment.damages, start=1):
        # Модель могла переплутати min і max або дати від'ємне число — виправляємо
        p_min, p_max = sorted((max(d.part_price_min, 0), max(d.part_price_max, 0)))
        l_min, l_max = sorted((max(d.labor_price_min, 0), max(d.labor_price_max, 0)))
        rows.append({
            "n": i, "part": d.part, "damage": d.damage_type, "severity": d.severity,
            "action": d.action, "part_min": p_min, "part_max": p_max,
            "labor_min": l_min, "labor_max": l_max,
            "sum_min": p_min + l_min, "sum_max": p_max + l_max,
            "color": BOX_COLORS[(i - 1) % len(BOX_COLORS)],
        })
        total["part_min"] += p_min
        total["part_max"] += p_max
        total["labor_min"] += l_min
        total["labor_max"] += l_max
    total["sum_min"] = total["part_min"] + total["labor_min"]
    total["sum_max"] = total["part_max"] + total["labor_max"]
    return rows, total


@app.template_filter("uah")
def uah(value):
    return f"{value:,}".replace(",", " ") + " ₴"


@app.route("/", methods=["GET", "POST"])
def index():
    ctx = {"error": None, "assessment": None, "rows": None, "total": None, "image": None}

    if request.method == "POST":
        file = request.files.get("photo")
        if not file or not file.filename:
            ctx["error"] = "Оберіть фото автомобіля."
            return render_template("index.html", **ctx)
        try:
            img, jpeg_bytes = prepare_image(file)
        except Exception:
            ctx["error"] = "Не вдалося відкрити файл. Завантажте фото у форматі JPG або PNG."
            return render_template("index.html", **ctx)

        assessment, error = ask_gemini(jpeg_bytes)
        if error:
            ctx["error"] = error
            ctx["image"] = to_data_url(img)
        elif not assessment.is_car:
            ctx["error"] = "На фото не знайдено автомобіль. Спробуйте інше фото."
            ctx["image"] = to_data_url(img)
        else:
            ctx["assessment"] = assessment
            ctx["rows"], ctx["total"] = build_estimate(assessment)
            ctx["image"] = to_data_url(draw_boxes(img, assessment.damages))

    return render_template("index.html", **ctx)


if __name__ == "__main__":
    app.run(debug=True, port=5001)
