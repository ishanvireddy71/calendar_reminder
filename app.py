from flask import Flask, render_template, request, jsonify, redirect, url_for
from datetime import datetime, timedelta
import calendar
import json
import os
import re
import uuid

app = Flask(__name__)

# Data storage
DATA_FILE = "reminders.json"
TODOS_FILE = "todos.json"

# ---------------------------------------------------------------------------
# AI integration (Anthropic Claude API)
# ---------------------------------------------------------------------------
# Smart Add and auto-categorization call the Anthropic API when ANTHROPIC_API_KEY
# is configured in the environment. If no key is set, a lightweight rule-based
# fallback keeps these features working without ever crashing the app.
AI_MODEL = "claude-sonnet-4-6"
_anthropic_client = None

CATEGORIES = ["Work", "Personal", "Health", "Birthday", "Deadline", "Social", "Other"]
CATEGORY_COLORS = {
    "Work": "#2F5FD6",
    "Personal": "#1E7A4C",
    "Health": "#C0392B",
    "Birthday": "#946C19",
    "Deadline": "#0B1E3D",
    "Social": "#5C6573",
    "Other": "#9AA1AC",
}

def get_anthropic_client():
    """Lazily initialize the Anthropic client. Returns None if unavailable."""
    global _anthropic_client
    if _anthropic_client is not None:
        return _anthropic_client
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return None
    try:
        import anthropic
        _anthropic_client = anthropic.Anthropic(api_key=api_key)
        return _anthropic_client
    except Exception:
        return None

def ai_smart_add(text, today_str):
    """
    Uses Claude to parse free-text input into a structured reminder or task.
    Falls back to a simple rule-based parser if the API is unavailable.
    """
    client = get_anthropic_client()
    if client is not None:
        try:
            system_prompt = (
                "You convert a short natural-language note into a structured calendar item. "
                f"Today's date is {today_str} (YYYY-MM-DD). "
                "Respond with ONLY a single JSON object, no markdown fences, no extra text, with keys: "
                '"type" (either "reminder" if a specific date/day is mentioned or implied, otherwise "task"), '
                '"title" (short, clean title with no date/time words), '
                '"date" (YYYY-MM-DD, only if type is reminder, else null), '
                '"time" ("HH:MM" 24h format, or "" if no time mentioned), '
                '"description" (short extra context, or ""), '
                f'"category" (one of {CATEGORIES}), '
                '"priority" (one of "low", "medium", "high", based on urgency words like urgent/asap/important).'
            )
            resp = client.messages.create(
                model=AI_MODEL,
                max_tokens=300,
                system=system_prompt,
                messages=[{"role": "user", "content": text}],
            )
            raw = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
            raw = raw.strip().strip("`")
            if raw.startswith("json"):
                raw = raw[4:].strip()
            parsed = json.loads(raw)
            parsed.setdefault("category", "Other")
            parsed.setdefault("priority", "medium")
            parsed["color"] = CATEGORY_COLORS.get(parsed.get("category"), "#9AA1AC")
            parsed["ai_generated"] = True
            return parsed
        except Exception:
            pass  # fall through to rule-based parser

    return rule_based_smart_add(text, today_str)

def rule_based_smart_add(text, today_str):
    """Heuristic fallback parser used when no API key is configured."""
    lower = text.lower()
    today = datetime.strptime(today_str, "%Y-%m-%d")

    weekdays = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
    date_val = None
    if "today" in lower:
        date_val = today.strftime("%Y-%m-%d")
    elif "tomorrow" in lower:
        date_val = (today + timedelta(days=1)).strftime("%Y-%m-%d")
    else:
        for i, wd in enumerate(weekdays):
            if wd in lower:
                days_ahead = (i - today.weekday()) % 7
                days_ahead = days_ahead or 7
                date_val = (today + timedelta(days=days_ahead)).strftime("%Y-%m-%d")
                break

    time_match = re.search(r'(\d{1,2})(:\d{2})?\s*(am|pm)', lower)
    time_val = ""
    if time_match:
        hour = int(time_match.group(1))
        minute = time_match.group(2)[1:] if time_match.group(2) else "00"
        if time_match.group(3) == "pm" and hour != 12:
            hour += 12
        if time_match.group(3) == "am" and hour == 12:
            hour = 0
        time_val = f"{hour:02d}:{minute}"

    priority = "high" if any(w in lower for w in ["urgent", "asap", "important", "critical"]) else \
               "low" if any(w in lower for w in ["someday", "whenever", "low priority"]) else "medium"

    category = "Other"
    if any(w in lower for w in ["work", "report", "meeting", "client", "project", "boss", "manager"]):
        category = "Work"
    elif any(w in lower for w in ["birthday", "anniversary"]):
        category = "Birthday"
    elif any(w in lower for w in ["doctor", "gym", "workout", "health", "appointment"]):
        category = "Health"
    elif any(w in lower for w in ["deadline", "due", "submit"]):
        category = "Deadline"
    elif any(w in lower for w in ["party", "dinner", "lunch", "friend", "hangout"]):
        category = "Social"

    title = re.sub(r'\b(today|tomorrow|next|urgent|asap|important)\b', '', text, flags=re.IGNORECASE)
    title = re.sub(r'\d{1,2}(:\d{2})?\s*(am|pm)', '', title, flags=re.IGNORECASE)
    for wd in weekdays:
        title = re.sub(rf'\b{wd}\b', '', title, flags=re.IGNORECASE)
    title = re.sub(r'\s+', ' ', title).strip(" ,.-") or text.strip()

    return {
        "type": "reminder" if date_val else "task",
        "title": title,
        "date": date_val,
        "time": time_val,
        "description": "",
        "category": category,
        "priority": priority,
        "color": CATEGORY_COLORS.get(category, "#9AA1AC"),
        "ai_generated": False,
    }

def ai_suggest_category(title, description=""):
    """Suggests a category/color for an existing reminder or task title."""
    client = get_anthropic_client()
    if client is not None:
        try:
            system_prompt = (
                f"Classify the following item into exactly one category from this list: {CATEGORIES}. "
                "Respond with ONLY the category word, nothing else."
            )
            resp = client.messages.create(
                model=AI_MODEL,
                max_tokens=10,
                system=system_prompt,
                messages=[{"role": "user", "content": f"{title}. {description}".strip()}],
            )
            raw = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
            category = raw if raw in CATEGORIES else "Other"
            return {"category": category, "color": CATEGORY_COLORS.get(category, "#9AA1AC")}
        except Exception:
            pass

    text = f"{title} {description}".lower()
    parsed = rule_based_smart_add(text, datetime.now().strftime("%Y-%m-%d"))
    return {"category": parsed["category"], "color": parsed["color"]}

def load_todos():
    if os.path.exists(TODOS_FILE):
        with open(TODOS_FILE, "r") as f:
            return json.load(f)
    return []

def save_todos(data):
    with open(TODOS_FILE, "w") as f:
        json.dump(data, f, indent=2, default=str)

def load_reminders():
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r") as f:
            return json.load(f)
    return {}

def save_reminders(data):
    with open(DATA_FILE, "w") as f:
        json.dump(data, f, indent=2, default=str)

def get_month_data(year, month):
    cal = calendar.Calendar()
    month_days = cal.monthdayscalendar(year, month)
    month_name = calendar.month_name[month]
    return month_days, month_name

@app.route("/")
def index():
    now = datetime.now()
    year = int(request.args.get("year", now.year))
    month = int(request.args.get("month", now.month))

    if month < 1:
        month = 12
        year -= 1
    elif month > 12:
        month = 1
        year += 1

    month_days, month_name = get_month_data(year, month)
    reminders = load_reminders()

    today = now.strftime("%Y-%m-%d")

    return render_template("calendar.html", 
                          year=year, 
                          month=month, 
                          month_name=month_name,
                          month_days=month_days,
                          reminders=reminders,
                          today=today,
                          calendar=calendar)

@app.route("/api/reminders/<date>")
def get_reminders(date):
    reminders = load_reminders()
    return jsonify(reminders.get(date, []))

@app.route("/api/reminders", methods=["POST"])
def add_reminder():
    data = request.json
    date = data.get("date")
    title = data.get("title")
    time = data.get("time", "")
    description = data.get("description", "")
    color = data.get("color", "#F4A6D7")

    if not date or not title:
        return jsonify({"error": "Date and title required"}), 400

    reminders = load_reminders()
    if date not in reminders:
        reminders[date] = []

    suggestion = ai_suggest_category(title, description)

    reminder = {
        "id": str(uuid.uuid4())[:8],
        "title": title,
        "time": time,
        "description": description,
        "color": color,
        "category": data.get("category") or suggestion["category"],
        "created": datetime.now().isoformat()
    }

    reminders[date].append(reminder)
    save_reminders(reminders)

    return jsonify({"success": True, "reminder": reminder})

@app.route("/api/reminders/<date>/<reminder_id>", methods=["DELETE"])
def delete_reminder(date, reminder_id):
    reminders = load_reminders()
    if date in reminders:
        reminders[date] = [r for r in reminders[date] if r["id"] != reminder_id]
        if not reminders[date]:
            del reminders[date]
        save_reminders(reminders)
    return jsonify({"success": True})

@app.route("/api/reminders/<date>/<reminder_id>", methods=["PUT"])
def update_reminder(date, reminder_id):
    data = request.json
    reminders = load_reminders()

    if date in reminders:
        for r in reminders[date]:
            if r["id"] == reminder_id:
                r["title"] = data.get("title", r["title"])
                r["time"] = data.get("time", r["time"])
                r["description"] = data.get("description", r["description"])
                r["color"] = data.get("color", r["color"])
                save_reminders(reminders)
                return jsonify({"success": True, "reminder": r})

    return jsonify({"error": "Reminder not found"}), 404

@app.route("/api/today-reminders")
def today_reminders():
    today = datetime.now().strftime("%Y-%m-%d")
    reminders = load_reminders()
    return jsonify(reminders.get(today, []))

@app.route("/api/reminders-count")
def reminders_count():
    year = int(request.args.get("year"))
    month = int(request.args.get("month"))
    prefix = f"{year:04d}-{month:02d}-"
    reminders = load_reminders()
    count = sum(len(items) for date, items in reminders.items() if date.startswith(prefix))
    return jsonify({"count": count})

# ---------------------------------------------------------------------------
# AI-powered routes
# ---------------------------------------------------------------------------

@app.route("/api/smart-add", methods=["POST"])
def smart_add():
    """
    Accepts free-text input (e.g. "submit report to manager next Friday 5pm, urgent")
    and returns a structured reminder/task suggestion using Claude, with a
    rule-based fallback when no API key is configured.
    """
    data = request.json or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Text required"}), 400

    today_str = datetime.now().strftime("%Y-%m-%d")
    result = ai_smart_add(text, today_str)
    result["ai_enabled"] = get_anthropic_client() is not None
    return jsonify(result)

@app.route("/api/suggest-category", methods=["POST"])
def suggest_category():
    data = request.json or {}
    title = data.get("title", "")
    description = data.get("description", "")
    if not title:
        return jsonify({"error": "Title required"}), 400
    suggestion = ai_suggest_category(title, description)
    suggestion["ai_enabled"] = get_anthropic_client() is not None
    return jsonify(suggestion)

# ---------------------------------------------------------------------------
# To-do list routes (server-side persistence)
# ---------------------------------------------------------------------------

@app.route("/api/todos")
def get_todos():
    return jsonify(load_todos())

@app.route("/api/todos", methods=["POST"])
def add_todo():
    data = request.json or {}
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "Text required"}), 400

    suggestion = ai_suggest_category(text)
    todo = {
        "id": str(uuid.uuid4())[:8],
        "text": text,
        "priority": data.get("priority", "medium"),
        "category": data.get("category") or suggestion["category"],
        "color": suggestion["color"],
        "done": False,
        "created": datetime.now().isoformat()
    }
    todos = load_todos()
    todos.insert(0, todo)
    save_todos(todos)
    return jsonify({"success": True, "todo": todo})

@app.route("/api/todos/<todo_id>", methods=["PUT"])
def update_todo(todo_id):
    data = request.json or {}
    todos = load_todos()
    for t in todos:
        if t["id"] == todo_id:
            if "done" in data:
                t["done"] = data["done"]
            if "text" in data:
                t["text"] = data["text"]
            if "priority" in data:
                t["priority"] = data["priority"]
            save_todos(todos)
            return jsonify({"success": True, "todo": t})
    return jsonify({"error": "Task not found"}), 404

@app.route("/api/todos/<todo_id>", methods=["DELETE"])
def delete_todo(todo_id):
    todos = load_todos()
    todos = [t for t in todos if t["id"] != todo_id]
    save_todos(todos)
    return jsonify({"success": True})

if __name__ == "__main__":
    print("\n" + "="*50)
    print("  Plannix — Calendar & Reminder App")
    print("="*50)
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("\n  Note: ANTHROPIC_API_KEY not set.")
        print("  Smart Add and auto-categorization will use the")
        print("  built-in rule-based fallback instead of Claude.")
    print("\n  Your app is running at:")
    print("  http://127.0.0.1:5000")
    print("\n  Press CTRL+C to stop\n")
    app.run(debug=True, port=5000)