from fastapi import FastAPI
from pydantic import BaseModel
import requests
import tempfile
# Some heavy optional dependencies may not be installed in all environments
# Guard imports so the process starts and we can log a helpful message instead of crashing.
try:
	from ultralytics import YOLO  # type: ignore
	ULTRALYTICS_AVAILABLE = True
except Exception:
	YOLO = None
	ULTRALYTICS_AVAILABLE = False
import os
from pathlib import Path
import logging
import re
import yaml
import json
import base64
from datetime import datetime
from typing import Optional
from dotenv import load_dotenv
from pymongo import MongoClient
import io
from PIL import Image, ImageDraw, ImageFont
try:
	import cloudinary
	import cloudinary.uploader
	CLOUDINARY_AVAILABLE = True
except Exception:
	cloudinary = None
	CLOUDINARY_AVAILABLE = False

# Gemini client import per latest SDK style
try:
	# genai may not be installed in all environments; silence type checker warnings
	from google import genai  # type: ignore
except Exception:
	genai = None

app = FastAPI()

class LocationRequest(BaseModel):
	image_url: str
	location_name: str
	location_coordinates: str
	date: str  # format: YYYY-MM-DD
	time: str  # format: HH:MM:SS (24hr)


class ReportRequest(BaseModel):
	"""Accepts full report payload from a client UI's Send button.
	Clients may provide image_url OR image_base64. Other fields are optional metadata.
	"""
	image_url: Optional[str] = None
	image_base64: Optional[str] = None
	location_name: Optional[str] = None
	location_coordinates: Optional[str] = None
	date: Optional[str] = None
	time: Optional[str] = None
	additional: Optional[dict] = None

# --- 1. Load Dataset Names for Class Mapping ---
with open(os.path.join(os.path.dirname(__file__), "..", "data.yaml"), encoding="utf-8") as f:
	yaml_data = yaml.safe_load(f)
CLASS_NAMES = yaml_data.get('names', [])

# --- 2. Create Threat Score Map (edit as appropriate to your application) ---
THREAT_SCORES = { # all keys are lowercase for robustness
	'bird': 0,
	'drone': 7,
	'a10': 10, 'ah64': 10, 'b1': 10, 'b2': 10, 'b21': 10, 'b52': 10, 'c130': 8,
	'c17': 8, 'c5': 9, 'ch47': 9, 'f117': 10, 'f14': 10, 'f15': 10, 'f16': 10, 'f18': 10, 'f22': 10,
	'f35': 10, 'f4': 10, 'kc135': 8, 'mq9': 9, 'rq4': 9, 'u2': 9, 'uh60': 8, 'v22': 8
}
def get_threat_score(label):
	return THREAT_SCORES.get(label.lower(), 5)

def danger_description(label):
	if label.lower() == 'bird':
		return 'Low threat: Bird is not dangerous.'
	if label.lower() == 'drone':
		return 'Warning: Drone detected. Potential for recon or payload.'
	if label.lower() in THREAT_SCORES and THREAT_SCORES[label.lower()] >= 8:
		return 'High threat: Fast, armed military or large aircraft detected.'
	return 'Unknown/unusual object: proceed with caution.'

SOFT_KILL_OPTIONS = {
    'bird': 'none',
    'drone': 'RF jammer, GPS spoofing, net gun, interceptor drone, drone capture, signal hijacking',
    'a10': 'none',
    'ah64': 'none',
    'b1': 'none',
    'b2': 'none',
    'b21': 'none',
    'b52': 'none',
    'c130': 'none',
    'c17': 'none',
    'c5': 'none',
    'ch47': 'none',
    'f117': 'none',
    'f14': 'none',
    'f15': 'none',
    'f16': 'none',
    'f18': 'none',
    'f22': 'none',
    'f35': 'none',
    'f4': 'none',
    'kc135': 'none',
    'mq9': 'RF jammer (if applicable C2 link), EW disruption',
    'rq4': 'EW disruption (if applicable)',
    'u2': 'none',
    'uh60': 'none',
    'v22': 'none',
}
HARD_KILL_OPTIONS = {
    'bird': 'none',
    'drone': 'projectile net, anti-drone gun, interceptor drone, laser system, water cannon',
    'a10': 'operator escalation (air defense command)',
    'ah64': 'operator escalation (air defense command)',
    'b1': 'operator escalation (air defense command)',
    'b2': 'operator escalation (air defense command)',
    'b21': 'operator escalation (air defense command)',
    'b52': 'operator escalation (air defense command)',
    'c130': 'operator escalation (air defense command)',
    'c17': 'operator escalation (air defense command)',
    'c5': 'operator escalation (air defense command)',
    'ch47': 'operator escalation (air defense command)',
    'f117': 'operator escalation (air defense command)',
    'f14': 'operator escalation (air defense command)',
    'f15': 'operator escalation (air defense command)',
    'f16': 'operator escalation (air defense command)',
    'f18': 'operator escalation (air defense command)',
    'f22': 'operator escalation (air defense command)',
    'f35': 'operator escalation (air defense command)',
    'f4': 'operator escalation (air defense command)',
    'kc135': 'operator escalation (air defense command)',
    'mq9': 'operator escalation (air defense command)',
    'rq4': 'operator escalation (air defense command)',
    'u2': 'operator escalation (air defense command)',
    'uh60': 'operator escalation (air defense command)',
    'v22': 'operator escalation (air defense command)',
}

HIGH_PRIORITY_REPORT = {
    'a10','ah64','b1','b2','b21','b52','c130','c17','c5','ch47','f117','f14','f15','f16','f18','f22','f35','f4','kc135','mq9','rq4','u2','uh60','v22'
}

# logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Ensure a logs directory and add a file handler for debug/info tracing
try:
	logs_root = Path(__file__).resolve().parent / "logs"
	logs_root.mkdir(exist_ok=True)
	fh = logging.FileHandler(logs_root / "debug.log")
	fh.setLevel(logging.DEBUG)
	fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
	fh.setFormatter(fmt)
	logger.addHandler(fh)
	# allow root level override via env
	env_level = os.environ.get("LOG_LEVEL")
	if env_level:
		try:
			logger.setLevel(getattr(logging, env_level.upper()))
		except Exception:
			pass
except Exception:
	# non-fatal if logging to file fails
	pass

# Load environment from .env if present
try:
	# load_dotenv returns True when a .env file was found and loaded
	DOTENV_LOADED = load_dotenv()
except Exception:
	# non-fatal if python-dotenv not installed or .env missing
	DOTENV_LOADED = False
	pass


def _mask_secret(val: Optional[str]) -> Optional[str]:
	"""Return a masked representation of a secret for safe inspection.
	Examples: 'abcd1234ef' -> 'abcd...3ef' (keeps a short prefix/suffix). For short values return '***'.
	If val is None or empty, returns None.
	"""
	if not val:
		return None
	s = str(val)
	if len(s) <= 6:
		return "***"
	# show first 4 and last 4 characters with ellipsis in the middle
	return f"{s[:4]}...{s[-4:]}"


@app.get("/env-check")
def env_check(show_all: bool = False):
	"""Return a safe summary of important environment variables and whether they are present.

	Query params:
	  - show_all (bool): when true, returns the list of all environment variable *names* visible to the process

	This endpoint NEVER returns raw secret values. It returns a boolean "present" and a masked sample via _mask_secret.
	"""
	important = [
		"MONGO_URI",
		"MONOG_URI",
		"OPERATOR_DB",
		"OPERATOR_COLLECTION",
		"CLOUDINARY_URL",
		"CLOUDINARY_CLOUD_NAME",
		"CLOUDINARY_API_KEY",
		"CLOUDINARY_API_SECRET",
		"GOOGLE_API_KEY",
		"MODEL_PATH",
		"LOG_LEVEL",
	]
	out = {"dotenv_loaded": bool(DOTENV_LOADED), "env": {}, "total_env_vars": len(os.environ)}
	for k in important:
		v = os.environ.get(k)
		out["env"][k] = {"present": bool(v), "masked": _mask_secret(v) if v else None}
	if show_all:
		# return only the names to avoid leaking values
		out["all_keys"] = sorted(list(os.environ.keys()))
	return out


@app.get("/cloudinary-config")
def cloudinary_config_diagnostic():
	"""Return a masked view of the Cloudinary SDK config as seen by the running process.

	This endpoint never returns raw secret values. It helps verify whether the SDK has been
	configured with an api_key/api_secret at runtime.
	"""
	if not CLOUDINARY_AVAILABLE:
		return {"status": "cloudinary_sdk_missing"}
	try:
		cfg = cloudinary.config()
	except Exception as e:
		logger.exception("Error reading cloudinary.config(): %s", e)
		return {"status": "error", "detail": "failed_to_read_cloudinary_config", "error": str(e)}
	# Safely mask
	cfg_dict = {
		"cloud_name": getattr(cfg, "cloud_name", None),
		"api_key_present": bool(getattr(cfg, "api_key", None)),
		"api_key_masked": _mask_secret(getattr(cfg, "api_key", None)),
		"api_secret_present": bool(getattr(cfg, "api_secret", None)),
		"api_secret_masked": _mask_secret(getattr(cfg, "api_secret", None)),
		"secure": getattr(cfg, "secure", None),
	}
	return {"status": "ok", "cloudinary_config": cfg_dict}

# Model path (can be overridden with environment variable MODEL_PATH)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "model" / "best.pt"
MODEL_PATH = os.environ.get("MODEL_PATH", str(DEFAULT_MODEL_PATH))

# Try to load the YOLO model but don't crash the app if it fails.
model = None
if ULTRALYTICS_AVAILABLE:
	try:
		model_path_obj = Path(MODEL_PATH)
		if model_path_obj.exists():
			logger.info(f"Loading YOLO model from {MODEL_PATH}")
			model = YOLO(str(model_path_obj))
			logger.info("YOLO model loaded successfully")
		else:
			logger.warning(f"YOLO model file not found at {MODEL_PATH}. Continuing without local model (Gemini fallback only).")
	except Exception as e:
		logger.warning(f"Failed to load YOLO model from {MODEL_PATH}: {e}. Continuing without local model.")
		model = None
else:
	logger.warning("ultralytics package not available; continuing without local YOLO model (Gemini fallback only).")


def call_gemini_with_image_url(image_url: str):
	api_key = os.environ.get("GOOGLE_API_KEY", "").strip()
	if not api_key or genai is None:
		return {
			"label": "",
			"threat_score": None,
			"description": "",
			"soft_kill": "",
			"hard_kill": ""
		}
	try:
		logger.debug("Calling Gemini fallback for image: %s", image_url)
		client = genai.Client(api_key=api_key)
		prompt = (
			"You are a defense AI vision analyst. Look at the image at this URL and answer in this exact format with pipe separators: "+
			"<label>|<threat_score 0-10>|<short reason>|<soft kill>|<hard kill>. Example: drone|7|Consumer quadcopter. May be used for recon or delivery.|jammer|net gun.\n"
			"Image URL: "+image_url
		)
		resp = client.models.generate_content(
			model="gemini-2.5-flash",
			contents=prompt,
		)
		text = (getattr(resp, "text", "") or "").strip()
		logger.debug("Gemini response text: %s", text)
		if "|" in text:
			parts = [p.strip() for p in re.split(r'\||\n', text) if p.strip()][:5]
			while len(parts) < 5: parts.append("")
			return {
				"label": parts[0],
				"threat_score": int(parts[1]) if parts[1].isdigit() else None,
				"description": parts[2],
				"soft_kill": parts[3],
				"hard_kill": parts[4]
			}
		# Fallback if response is not in expected pipe-delimited format
		return {
			"label": "",
			"threat_score": None,
			"description": "",
			"soft_kill": "",
			"hard_kill": ""
		}
	except Exception as e:
		return {
			"label": "",
			"threat_score": None,
			"description": "",
			"soft_kill": "",
			"hard_kill": ""
		}


def _load_config():
	"""Load config.json from project root if present. Returns dict or {}."""
	try:
		root = Path(__file__).resolve().parent
		cfg_path = root / "config.json"
		if cfg_path.exists():
			with open(cfg_path, "r", encoding="utf-8") as f:
				return json.load(f)
	except Exception:
		pass
	return {}


def send_to_operator_db(report: dict):
	"""Attempt to write the supplied report dict into the operator MongoDB.
	Uses env vars: MONGO_URI (or MONOG_URI), OPERATOR_DB (default: operator), OPERATOR_COLLECTION (default: reports).
	Returns a dict with outcome information.
	"""
	uri = os.environ.get("MONGO_URI") or os.environ.get("MONOG_URI")
	logger.debug("send_to_operator_db: checking for MONGO URI")
	if not uri:
		logger.info("No MONGO_URI/MONOG_URI found; skipping operator DB write")
		return {"status": "no_mongo_uri"}
	db_name = os.environ.get("OPERATOR_DB", "operator")
	coll_name = os.environ.get("OPERATOR_COLLECTION", "reports")
	client = None
	try:
		logger.debug("Connecting to MongoDB at %s", uri)
		client = MongoClient(uri, serverSelectionTimeoutMS=5000)
		# quick ping to verify connection
		client.admin.command('ping')
		db = client[db_name]
		coll = db[coll_name]
		# Ensure we don't store unserializable types
		doc = dict(report)
		doc.setdefault("created_at", datetime.utcnow().isoformat() + "Z")
		res = coll.insert_one(doc)
		logger.info("Inserted operator log id=%s", str(res.inserted_id))
		return {"status": "inserted", "id": str(res.inserted_id)}
	except Exception as e:
		logger.exception("Failed to insert operator log: %s", e)
		return {"status": "error", "detail": str(e)}
	finally:
		try:
			if client:
				client.close()
		except Exception:
			pass


def fetch_operator_logs(limit: int = 50, since: Optional[str] = None, location_name: Optional[str] = None):
	"""Fetch recent operator logs from MongoDB.
	Params:
	  - limit: max number of documents to return (default 50)
	  - since: ISO datetime string (e.g. 2025-10-30T12:00:00Z) to filter created_at >= since
	  - location_name: optional filter to match `location_name` field
	Returns a dict with status and logs list or error detail.
	"""
	uri = os.environ.get("MONGO_URI") or os.environ.get("MONOG_URI")
	if not uri:
		return {"status": "no_mongo_uri", "logs": []}
	db_name = os.environ.get("OPERATOR_DB", "operator")
	coll_name = os.environ.get("OPERATOR_COLLECTION", "reports")
	client = None
	try:
		client = MongoClient(uri, serverSelectionTimeoutMS=5000)
		client.admin.command('ping')
		db = client[db_name]
		coll = db[coll_name]
		query = {}
		if since:
			# created_at stored as ISO-8601 string; lexicographic compare works for ISO strings
			query["created_at"] = {"$gte": since}
		if location_name:
			query["location_name"] = location_name
		cursor = coll.find(query).sort("created_at", -1).limit(int(limit))
		logs = []
		for doc in cursor:
			# convert ObjectId to string and remove Mongo internals if present
			doc = dict(doc)
			if "_id" in doc:
				doc["_id"] = str(doc["_id"])
			logs.append(doc)
		return {"status": "ok", "count": len(logs), "logs": logs}
	except Exception as e:
		return {"status": "error", "detail": str(e)}
	finally:
		try:
			if client:
				client.close()
		except Exception:
			pass


def annotate_image(image_path: str, boxes_xyxy: list, classes: list, confs: list, class_names: list, overlay_text: Optional[str] = None):
	"""Draw boxes and labels on image and return (saved_path, base64_string).
	boxes_xyxy: list of [x1,y1,x2,y2]
	classes: list of int class indices
	confs: list of float confidences
	class_names: list mapping class index to name
	overlay_text: optional text to render prominently when no boxes are present (e.g. Gemini label)
	"""
	logger.debug("annotate_image: opening image %s (boxes=%d)", image_path, len(boxes_xyxy) if boxes_xyxy else 0)
	try:
		img = Image.open(image_path).convert("RGB")
	except Exception as e:
		return {"status": "error", "detail": f"failed_open_image: {e}", "path": None, "base64": None}
	draw = ImageDraw.Draw(img)
	# Prepare font variables in outer scope so static analyzers see them defined
	label_font = None
	conf_font = None
	font = None
	try:
		# Try to load a TrueType font for larger, nicer text. Fall back to default.
		for fname, size in [("arial.ttf", 28), ("DejaVuSans-Bold.ttf", 28), ("arial.ttf", 24)]:
			try:
				label_font = ImageFont.truetype(fname, size)
				conf_font = ImageFont.truetype(fname, max(14, int(size * 0.7)))
				font = label_font
				break
			except Exception:
				# try next candidate
				pass
		# ultimate fallback
		if font is None:
			font = ImageFont.load_default()
			label_font = font
			conf_font = font
	except Exception:
		# If anything goes wrong, use PIL default font
		font = ImageFont.load_default()
		label_font = font
		conf_font = font
	# Ensure fonts exist (static analyzers may warn otherwise)
	if label_font is None:
		label_font = ImageFont.load_default()
	if conf_font is None:
		conf_font = ImageFont.load_default()
	# If there are no detection boxes but we have overlay_text, render it centered on the image
	if (not boxes_xyxy or len(boxes_xyxy) == 0) and overlay_text:
		try:
			w, h = img.size
			# measure text size
			try:
				text_bbox = draw.textbbox((0, 0), overlay_text, font=label_font)
			except Exception:
				# fallback measurement
				text_bbox = (0, 0, draw.textlength(overlay_text, font=label_font), 20)
			text_w = text_bbox[2] - text_bbox[0]
			text_h = text_bbox[3] - text_bbox[1]
			x = max(10, (w - text_w) / 2)
			y = max(10, (h - text_h) / 2)
			pad = 8
			# background box
			draw.rectangle([x - pad, y - pad, x + text_w + pad, y + text_h + pad], fill="red")
			# draw the overlay text
			draw.text((x, y), overlay_text, fill="white", font=label_font)
		except Exception:
			# If anything goes wrong, ignore and continue (we still save original image)
			pass
	# draw boxes if provided
	for i, box in enumerate(boxes_xyxy):
		try:
			x1, y1, x2, y2 = map(float, box)
			draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
			label = None
			if classes and i < len(classes):
				idx = int(classes[i]) if classes[i] is not None else None
				if idx is not None and idx < len(class_names):
					label = class_names[idx]
			conf = f"{confs[i]:.2f}" if confs and i < len(confs) else ""
			text = f"{label} {conf}".strip() if label else conf
			if text:
				# Split into label and confidence to render with different sizes
				label_text = label if label else ""
				conf_text = f"{conf}" if conf else ""
				# Compose display: label on left, confidence on right
				display = (label_text + " " + conf_text).strip()
				# Measure sizes
				try:
					label_bbox = draw.textbbox((0, 0), label_text, font=label_font) if label_text else (0, 0, 0, 0)
					conf_bbox = draw.textbbox((0, 0), conf_text, font=conf_font) if conf_text else (0, 0, 0, 0)
					# compute total width/height inside the try block so we only use bbox values when available
					total_w = (label_bbox[2] - label_bbox[0]) + (conf_bbox[2] - conf_bbox[0]) + (6 if label_text and conf_text else 0)
					total_h = max(label_bbox[3] - label_bbox[1], conf_bbox[3] - conf_bbox[1])
				except Exception:
					# ensure bbox variables exist for later math
					label_bbox = (0, 0, 0, 0)
					conf_bbox = (0, 0, 0, 0)
					total_w, total_h = (0, 0)
				# Position above the box
				tx = x1
				ty = max(0, y1 - total_h - 6)
				# background box for text
				draw.rectangle([tx, ty, tx + total_w + 6, ty + total_h + 4], fill="red")
				# draw label then confidence
				cur_x = tx + 3
				if label_text:
					draw.text((cur_x, ty + 2), label_text, fill="white", font=label_font)
					lb_w = label_bbox[2] - label_bbox[0] if label_text else 0
					cur_x += lb_w + (3 if conf_text else 0)
				if conf_text:
					draw.text((cur_x, ty + 2), conf_text, fill="white", font=conf_font)
		except Exception:
			continue
	# Save annotated image to logs
	try:
		logs_dir = Path(__file__).resolve().parent / "logs"
		logs_dir.mkdir(exist_ok=True)
		out_path = logs_dir / f"annotated_{datetime.utcnow().strftime('%Y%m%dT%H%M%S%f')}.jpg"
		img.save(out_path, format="JPEG")
		logger.info("Annotated image saved to %s", out_path)
		# base64
		buf = io.BytesIO()
		img.save(buf, format="JPEG")
		b64 = base64.b64encode(buf.getvalue()).decode("ascii")
		return {"status": "ok", "path": str(out_path), "base64": b64}
	except Exception as e:
		return {"status": "error", "detail": str(e), "path": None, "base64": None}


def upload_to_cloudinary(file_path: str):
	"""Upload a local file to Cloudinary if credentials are present.
	Looks for CLOUDINARY_URL env var or CLOUDINARY_CLOUD_NAME + CLOUDINARY_API_KEY + CLOUDINARY_API_SECRET.
	Returns dict {status, url} or {status, detail}.
	"""
	try:
		logger.debug("upload_to_cloudinary: checking configuration for Cloudinary upload")
		if not CLOUDINARY_AVAILABLE or cloudinary is None:
			logger.info("Cloudinary SDK not installed in this environment; skipping upload")
			return {"status": "cloudinary_not_installed"}
		# Ensure Cloudinary is configured. It's possible .env was loaded after module import,
		# so configure here explicitly from environment variables if needed.
		cloudinary_url = os.environ.get("CLOUDINARY_URL")
		cloud_name = os.environ.get("CLOUDINARY_CLOUD_NAME")
		api_key = os.environ.get("CLOUDINARY_API_KEY")
		api_secret = os.environ.get("CLOUDINARY_API_SECRET")
		# sanitize common accidental quoting/whitespace from env values
		def _clean(v):
			if not v:
				return None
			v2 = str(v).strip()
			if (v2.startswith('"') and v2.endswith('"')) or (v2.startswith("'") and v2.endswith("'")):
				v2 = v2[1:-1]
			return v2
		cloudinary_url = _clean(cloudinary_url)
		cloud_name = _clean(cloud_name)
		api_key = _clean(api_key)
		api_secret = _clean(api_secret)
		logger.debug("Cloudinary env presence: cloudinary_url=%s cloud_name=%s api_key_present=%s api_secret_present=%s",
			bool(cloudinary_url), bool(cloud_name), bool(api_key), bool(api_secret))
		if not (cloudinary_url or (cloud_name and api_key and api_secret)):
			logger.info("Cloudinary not configured; skipping upload")
			return {"status": "no_cloudinary_config"}
		# Prefer configuring with CLOUDINARY_URL when present
		
		# Configure Cloudinary and verify the SDK picked up the API key
		try:
			if cloudinary is not None:
				if cloudinary_url:
					cloudinary.config(cloudinary_url=cloudinary_url)
				else:
					cloudinary.config(cloud_name=cloud_name, api_key=api_key, api_secret=api_secret, secure=True)
		except Exception as e:
			logger.warning("cloudinary.config failed: %s", e)

		# Verify config contains an api_key; cloudinary.config() stores attributes on the config object
		cfg_api_key = None
		try:
			if cloudinary is not None:
				cfg = cloudinary.config()
				cfg_api_key = getattr(cfg, 'api_key', None)
		except Exception:
			cfg_api_key = None
		if not cfg_api_key:
			# Try parsing CLOUDINARY_URL ourselves as a fallback (format: cloudinary://<api_key>:<api_secret>@<cloud_name>)
			if cloudinary_url:
				m = re.match(r"cloudinary://(?P<key>[^:]+):(?P<secret>[^@]+)@(?P<name>.+)", cloudinary_url)
				if m:
					try:
						parsed_key = m.group('key')
						parsed_secret = m.group('secret')
						parsed_name = m.group('name')
						logger.info("Parsed CLOUDINARY_URL; configuring cloudinary with parsed credentials (masked key=%s)", _mask_secret(parsed_key))
						# Attempt to configure the SDK first
						try:
							if cloudinary is not None:
								cloudinary.config(cloud_name=parsed_name, api_key=parsed_key, api_secret=parsed_secret, secure=True)
						except Exception:
							pass
						# re-check
						try:
							if cloudinary is not None:
								cfg = cloudinary.config()
								cfg_api_key = getattr(cfg, 'api_key', None)
						except Exception:
							cfg_api_key = None
					except Exception:
						cfg_api_key = None
					# If SDK still doesn't have api_key, perform a direct REST upload as a final fallback
					if not cfg_api_key and m:  # Added 'and m' to ensure regex match succeeded
						try:
							# build signed params and upload to Cloudinary REST endpoint
							import hashlib, time
							timestamp = int(time.time())
							params = f"timestamp={timestamp}"
							signature = hashlib.sha1((params + parsed_secret).encode('utf-8')).hexdigest()
							upload_url = f"https://api.cloudinary.com/v1_1/{parsed_name}/image/upload"
							with open(file_path, 'rb') as f:
								files = {'file': f}
								data = {'api_key': parsed_key, 'timestamp': timestamp, 'signature': signature}
								r = requests.post(upload_url, files=files, data=data, timeout=30)
								try:
									rj = r.json()
								except Exception:
									rj = {'status_code': r.status_code, 'text': r.text}
								if r.status_code >= 200 and r.status_code < 300:
									logger.info("Direct Cloudinary REST upload successful (fallback)")
									return {"status": "uploaded", "url": rj.get('secure_url') or rj.get('url'), "raw": rj}
								else:
									logger.warning("Direct Cloudinary REST upload failed: %s", rj)
									return {"status": "error", "detail": "rest_upload_failed", "raw": rj}
						except Exception as e:
							logger.exception("Direct Cloudinary REST upload attempt failed: %s", e)
							# fall through to final error below
							cfg_api_key = None
				
			if not cfg_api_key:
				logger.error("Cloudinary configuration incomplete: api_key not found after attempts. Env masked api_key=%s", _mask_secret(api_key))
				return {"status": "error", "detail": "cloudinary_config_missing_api_key", "masked_api_key": _mask_secret(api_key)}

		# perform upload in its own try/except to capture SDK errors cleanly
		res = None
		try:
			if cloudinary is not None and cloudinary.uploader is not None:
				logger.info("Uploading %s to Cloudinary...", file_path)
				res = cloudinary.uploader.upload(file_path, resource_type="image")
			else:
				logger.warning("Cloudinary uploader not available; cannot upload")
				return {"status": "error", "detail": "cloudinary_uploader_unavailable"}
		except Exception as e:
			logger.exception("Cloudinary upload failed: %s", e)
			return {"status": "error", "detail": str(e)}

		if not res:
			logger.warning("Cloudinary upload returned no result object")
			return {"status": "error", "detail": "no_response_from_cloudinary"}

		url = res.get("secure_url") or res.get("url")
		if url:
			logger.info("Cloudinary upload successful: %s", url)
			return {"status": "uploaded", "url": url}
		logger.warning("Cloudinary upload returned no url; raw response: %s", res)
		return {"status": "error", "detail": "no_url_returned", "raw": res}
	except Exception as e:
		logger.exception("Cloudinary upload failed: %s", e)
		return {"status": "error", "detail": str(e)}


def send_to_logging_endpoint(report: dict, dry_run: bool = False):
	"""Send report dict to configured logging endpoint.
	If no endpoint configured or POST fails, append to local logs/reports.jsonl.
	Returns a dict with outcome and remote response (if any).
	"""
	cfg = _load_config()
	endpoint = cfg.get("logging_endpoint")
	headers = {"Content-Type": "application/json"}
	timestamp = datetime.utcnow().isoformat() + "Z"
	report_with_meta = {
		"timestamp": timestamp,
		"report": report
	}
	# If dry_run or no endpoint configured, write locally
	logger.debug("send_to_logging_endpoint: endpoint=%s dry_run=%s", endpoint, dry_run)
	if dry_run or not endpoint:
		try:
			logs_dir = Path(__file__).resolve().parent / "logs"
			logs_dir.mkdir(exist_ok=True)
			log_file = logs_dir / "reports.jsonl"
			with open(log_file, "a", encoding="utf-8") as f:
				f.write(json.dumps(report_with_meta, ensure_ascii=False) + "\n")
			logger.info("Saved report locally to %s", log_file)
			return {"status": "saved_local", "path": str(log_file)}
		except Exception as e:
			logger.exception("Failed to save local report: %s", e)
			return {"status": "error", "detail": f"failed_local_save: {e}"}
	# Try to POST to endpoint
	try:
		logger.info("Posting report to logging endpoint %s", endpoint)
		resp = requests.post(endpoint, json=report_with_meta, headers=headers, timeout=10)
		try:
			body = resp.json()
		except Exception:
			body = resp.text
		if resp.status_code >= 200 and resp.status_code < 300:
			return {"status": "posted", "code": resp.status_code, "response": body}
		# on non-2xx, also save locally for resilience
		logs_dir = Path(__file__).resolve().parent / "logs"
		logs_dir.mkdir(exist_ok=True)
		log_file = logs_dir / "reports.jsonl"
		with open(log_file, "a", encoding="utf-8") as f:
			f.write(json.dumps({"http_status": resp.status_code, **report_with_meta}, ensure_ascii=False) + "\n")
		return {"status": "posted_but_saved_locally", "code": resp.status_code, "response": body}
	except Exception as e:
		# save locally
		try:
			logs_dir = Path(__file__).resolve().parent / "logs"
			logs_dir.mkdir(exist_ok=True)
			log_file = logs_dir / "reports.jsonl"
			with open(log_file, "a", encoding="utf-8") as f:
				f.write(json.dumps({"error": str(e), **report_with_meta}, ensure_ascii=False) + "\n")
			return {"status": "error_saved_local", "detail": str(e), "path": str(log_file)}
		except Exception as ee:
			return {"status": "error", "detail": f"failed_saving_local_after_post_error: {ee}"}


@app.post("/process-location")

def process_location(request: LocationRequest):
	logger.info("process_location: request received for location=%s image_url=%s", request.location_name, request.image_url)
	# Download the image from the given URL
	try:
		logger.debug("Downloading image from %s", request.image_url)
		response = requests.get(request.image_url)
		response.raise_for_status()
		with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_img:
			tmp_img.write(response.content)
			temp_img_path = tmp_img.name
	except Exception as e:
		logger.exception("Failed to download image: %s", e)
		return {"status": "error", "detail": f"Failed to download image: {e}"}

	# Run detection (use YOLO if loaded, otherwise fall back to Gemini)
	try:
		best_conf = 0.0
		label = None
		name = None
		# prepare containers for any detections
		boxes_all = []
		confs = []
		clses = []
		if model is not None:
			logger.debug("Local YOLO model present; running prediction")
			results = model.predict(temp_img_path)
			boxes_all = []
			confs = []
			clses = []
			if results and results[0].boxes is not None and len(results[0].boxes) > 0:
				boxes = results[0].boxes
				# attempt to extract xyxy coords
				try:
					boxes_xyxy = boxes.xyxy.tolist()
				except Exception:
					boxes_xyxy = []
				try:
					confs = boxes.conf.tolist()
				except Exception:
					confs = []
				try:
					clses = boxes.cls.tolist()
				except Exception:
					clses = []
				boxes_all = boxes_xyxy
				# determine best detection
				if confs:
					max_idx = int(max(range(len(confs)), key=lambda i: confs[i]))
					best_conf = float(confs[max_idx])
					label = int(clses[max_idx]) if clses else None
					if label is not None and label < len(CLASS_NAMES):
						name = CLASS_NAMES[label]
			else:
				boxes_all = []
				confs = []
				clses = []
		else:
			logger.info("No local model loaded; will use Gemini fallback")
			# no local model loaded -> force fallback to Gemini
			best_conf = 0.0
			label = None
			name = None
		logger.debug("Best confidence: %s", best_conf)
		confidence_ok = best_conf > 0.5
		fallback_used = False
		source = "yolo" if (model is not None and confidence_ok) else "gemini"
		threat_score = 0
		report_to_operator = False
		description = ""
		soft_kill = ""
		hard_kill = ""
		gemini_label = ""
		gemini_threat_score = None
		gemini_description = ""
		gemini_soft_kill = ""
		gemini_hard_kill = ""
		if confidence_ok and name:
			threat_score = get_threat_score(name)
			description = danger_description(name)
			report_to_operator = threat_score >= 8 or name.lower() in HIGH_PRIORITY_REPORT
			soft_kill = SOFT_KILL_OPTIONS.get(name.lower(), "unknown")
			hard_kill = HARD_KILL_OPTIONS.get(name.lower(), "unknown")
		else:
			fallback_used = True
			logger.info("Using Gemini fallback for image analysis")
			gem_results = call_gemini_with_image_url(request.image_url)
			gemini_label = gem_results.get('label', '')
			gemini_threat_score = gem_results.get('threat_score')
			gemini_description = gem_results.get('description', '')
			gemini_soft_kill = gem_results.get('soft_kill', '')
			gemini_hard_kill = gem_results.get('hard_kill', '')
			report_to_operator = (gemini_threat_score or 0) >= 8
		# Build response
		response = {
			"status": "success",
			"confidence": best_conf,
			"label": name if confidence_ok else label,
			"threat_score": threat_score if confidence_ok else gemini_threat_score,
			"recommend_report": report_to_operator,
			"description": description if confidence_ok else gemini_description,
			"soft_kill": soft_kill if confidence_ok else gemini_soft_kill,
			"hard_kill": hard_kill if confidence_ok else gemini_hard_kill,
			"fallback_used": fallback_used,
			"gemini_label": gemini_label,
			"source": source
		}

		# Create an annotated image when possible. If the model produced boxes, annotate them.
		# If no boxes but Gemini provided a label, render an overlay text instead so the
		# response still contains a visual artifact.
		try:
			if model is not None and boxes_all and len(boxes_all) > 0:
				logger.info("Detected %d boxes; creating annotated image", len(boxes_all))
				annot = annotate_image(temp_img_path, boxes_all, clses, confs, CLASS_NAMES)
				response["annotated_image_path"] = annot.get("path")
			elif (not boxes_all or len(boxes_all) == 0) and gemini_label:
				logger.info("No detection boxes; creating annotated image with Gemini label overlay: %s", gemini_label)
				annot = annotate_image(temp_img_path, [], [], [], CLASS_NAMES, overlay_text=gemini_label)
				response["annotated_image_path"] = annot.get("path")
			else:
				response["annotated_image_path"] = None
		except Exception as e:
			logger.exception("Failed to annotate image: %s", e)
			response["annotated_image_path"] = None

		# If we have an annotated image file, try to upload to Cloudinary (best-effort)
		try:
			cloud_url = None
			annotated_path = response.get("annotated_image_path")
			if annotated_path:
				logger.debug("Attempting to upload annotated image to Cloudinary: %s", annotated_path)
				upload_out = upload_to_cloudinary(annotated_path)
				# Only include the cloud URL if upload was successful
				if isinstance(upload_out, dict) and upload_out.get("status") == "uploaded":
					cloud_url = upload_out.get("url")
					response["annotated_image_cloud_url"] = cloud_url
				else:
					logger.debug("Cloudinary upload not successful: %s", upload_out)
					response["annotated_image_cloud_url"] = None
		except Exception:
			logger.exception("Error while attempting Cloudinary upload")
			response["annotated_image_cloud_url"] = None

		# Attempt to write an operator-facing log entry (non-blocking best-effort)
		try:
			operator_payload = {
				"image_url": request.image_url,
				"location_name": request.location_name,
				"location_coordinates": request.location_coordinates,
				"date": request.date,
				"time": request.time,
				"analysis": response,
			}
			logger.debug("Sending operator payload to MongoDB (best-effort)")
			mongo_outcome = send_to_operator_db(operator_payload)
			logger.debug("Mongo outcome: %s", mongo_outcome)
			response["operator_log"] = mongo_outcome
		except Exception as e:
			logger.exception("Failed to write operator log: %s", e)
			response["operator_log"] = {"status": "error", "detail": str(e)}

		# Clean up temporary image file
		try:
			if os.path.exists(temp_img_path):
				logger.debug("Removing temporary image %s", temp_img_path)
				os.unlink(temp_img_path)
		except Exception:
			logger.exception("Failed to remove temporary image %s", temp_img_path)

		return response
	except Exception as e:
		return {"status": "error", "detail": str(e)}



@app.post("/submit-report")
def submit_report(report: ReportRequest, dry_run: bool = False):
	"""Endpoint to receive a full report from a client 'Send' button.
	The server will forward the report to the configured logging endpoint (config.json -> logging_endpoint)
	or save it locally under `logs/reports.jsonl` when no endpoint is set or on failure.
	Set query param `?dry_run=true` to force local save.
	"""
	try:
		# Normalize incoming Pydantic model to a dict
		payload = report.dict()
		# Best-effort: write to operator MongoDB if configured
		try:
			mongo_outcome = send_to_operator_db(payload)
		except Exception as e:
			mongo_outcome = {"status": "error", "detail": str(e)}

		# If dry_run=false and a logging endpoint is configured, forward it there as well
		result = send_to_logging_endpoint(payload, dry_run=dry_run)
		return {"status": "ok", "outcome": result, "operator_log": mongo_outcome}
	except Exception as e:
		logger.exception("Failed to handle submit-report")
		return {"status": "error", "detail": str(e)}



@app.get("/operator-logs")
def operator_logs(limit: int = 50, since: Optional[str] = None, location_name: Optional[str] = None):
		"""Fetch recent operator logs from the operator DB.

		Query params:
			- limit: max number of documents to return (default 50)
			- since: ISO datetime string filter on `created_at` (e.g. 2025-10-30T12:00:00Z)
			- location_name: filter by `location_name` field
		"""
		return fetch_operator_logs(limit=limit, since=since, location_name=location_name)


if __name__ == "__main__":
	# Run a development server when executed directly. For production use
	# run `uvicorn main:app --host 0.0.0.0 --port 8000` or use a process manager.
	try:
		import uvicorn
		logger.info("Starting Uvicorn server on 0.0.0.0:8000")
		uvicorn.run("main:app", host="0.0.0.0", port=8000, log_level="info")
	except Exception as e:
		logger.error(f"Failed to start Uvicorn: {e}")
