import os
import shutil
import json
import re
from typing import TypedDict, List
from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq

# ---------- INIT ---------
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

app = Flask(__name__)

if not GROQ_API_KEY:
    raise Exception("❌ GROQ_API_KEY missing in .env")

# Model configuration
llm = ChatGroq(
    api_key=GROQ_API_KEY,
    model_name="llama-3.1-8b-instant",
    temperature=0
)

# ---------- STATE ----------
default_categories = [
    "Images", "Documents", "Finance", "Code",
    "Videos", "University", "Installers", "Archives"
]

existing_folders = []
user_added_categories = []

# ---------- UTILS ----------
def scan_existing_folders(path):
    """Scans the target directory to identify current sub-folders."""
    global existing_folders
    if not os.path.exists(path) or not os.path.isdir(path):
        existing_folders = []
        return []
    
    existing_folders = [
        f for f in os.listdir(path)
        if os.path.isdir(os.path.join(path, f))
    ]
    return existing_folders

def get_active_categories():
    """Combines all category sources for the AI to use."""
    active = set(default_categories + existing_folders + user_added_categories)
    return list(active)

def get_file_preview(filepath):
    """Extracts text content for the AI to classify accurately."""
    ext = os.path.splitext(filepath)[1].lower()
    try:
        if ext == ".pdf":
            from pypdf import PdfReader
            return PdfReader(filepath).pages[0].extract_text()[:500]
        elif ext == ".docx":
            from docx import Document
            doc = Document(filepath)
            return " ".join([p.text for p in doc.paragraphs[:3]])
        elif ext in [".txt", ".csv", ".md"]:
            return open(filepath, "r", errors="ignore").read(500)
        return ""
    except Exception:
        return ""

# ---------- AGENT GRAPH ----------
class AgentState(TypedDict):
    filepath: str
    filename: str
    valid_categories: List[str]
    category: str
    new_name: str

def classifier_node(state: AgentState):
    """AI node that decides the folder and clean filename."""
    filename = state["filename"]
    preview = get_file_preview(state["filepath"])

    prompt = f"""
You are an expert AI file organizer.
TARGET CATEGORIES: {state['valid_categories']}
FILE NAME: {filename}
CONTENT PREVIEW: {preview}

TASK:
1. Pick the best category from the list above.
2. Rename the file to a clean, snake_case format.
3. Respond ONLY in valid JSON format.

JSON STRUCTURE:
{{"category": "Folder", "name": "clean_name.ext"}}
"""
    try:
        res = llm.invoke(prompt).content.strip()
        if "```" in res:
            res = res.split("```")[1].replace("json", "").strip()
        data = json.loads(res)
        return {
            "category": data.get("category", "Uncategorized"),
            "new_name": data.get("name", filename)
        }
    except Exception:
        return {"category": "Uncategorized", "new_name": filename}

def mover_node(state: AgentState):
    """Node that executes the physical move on the disk."""
    src = state["filepath"]
    category = state["category"]
    base = os.path.dirname(src)
    target_dir = os.path.join(base, category)
    
    # Ensure target directory exists
    os.makedirs(target_dir, exist_ok=True)
    
    # Sanitize and prepare destination path
    clean_name = re.sub(r'[\\/*?:"<>|]', "", state["new_name"])
    dst = os.path.join(target_dir, clean_name)
    
    try:
        if src != dst:
            shutil.move(src, dst)
    except Exception:
        pass
    return state

# Build the Graph
workflow = StateGraph(AgentState)
workflow.add_node("classifier", classifier_node)
workflow.add_node("mover", mover_node)
workflow.set_entry_point("classifier")
workflow.add_edge("classifier", "mover")
workflow.add_edge("mover", END)
agent = workflow.compile()

# ---------- ROUTES ----------
@app.route("/")
def home():
    """Renders the main dashboard."""
    return render_template(
        "index.html",
        default_categories=default_categories,
        user_added=user_added_categories
    )

@app.route("/update_path", methods=["POST"])
def update_path():
    """Updates the folder list when the user types a new path."""
    path = request.json.get("folder", "")
    folders = scan_existing_folders(path)
    return jsonify(existing=folders)

@app.route("/add_category", methods=["POST"])
def add_category():
    """Manually adds a user-defined category tag."""
    new_cat = request.json.get("category", "").strip()
    if new_cat and new_cat not in user_added_categories:
        user_added_categories.append(new_cat)
    return jsonify(user_added=user_added_categories)

@app.route("/run", methods=["POST"])
def run():
    """Triggers the full organization process."""
    folder = request.json.get("folder", "")
    if not os.path.exists(folder):
        return jsonify(success=False, message="Path does not exist")

    files = [f for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f))]
    detailed_results = []
    
    for f in files:
        # Invoke the LangGraph Agent for each file
        state = agent.invoke({
            "filepath": os.path.join(folder, f),
            "filename": f,
            "valid_categories": get_active_categories(),
            "category": "",
            "new_name": ""
        })
        # Record the movement for the operation logs
        detailed_results.append({"file": f, "target": state["category"]})

    return jsonify(success=True, results=detailed_results)

@app.route("/remove_folder", methods=["POST"])
def remove_folder():
    """Moves files out of a folder and deletes the folder (Dissolve)."""
    folder_path = request.json.get("folder", "")
    if not os.path.exists(folder_path):
        return jsonify(success=False)

    parent = os.path.dirname(folder_path)
    try:
        for file in os.listdir(folder_path):
            shutil.move(os.path.join(folder_path, file), os.path.join(parent, file))
        os.rmdir(folder_path)
        return jsonify(success=True)
    except Exception as e:
        return jsonify(success=False, message=str(e))

if __name__ == "__main__":
    app.run(debug=True)