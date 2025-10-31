import requests
import base64
from pathlib import Path

# Update these values as needed
SERVER = "http://127.0.0.1:8000"
ENDPOINT = f"{SERVER}/process-location"

payload = {
    "image_url": "https://thewowstyle.com/wp-content/uploads/2015/01/nature-images-6.j",
    "location_name": "Test Site",
    "location_coordinates": "0.0000,0.0000",
    "date": "2025-10-31",
    "time": "12:00:00"
}

print(f"Posting to {ENDPOINT} with image_url={payload['image_url']}")
try:
    r = requests.post(ENDPOINT, json=payload, timeout=60)
    print("HTTP", r.status_code)
    data = r.json()
except Exception as e:
    print("Request failed:", e)
    raise

print("Response keys:", list(data.keys()))

# Save annotated image if present
b64 = data.get("annotated_image_base64")
if b64:
    out_dir = Path(__file__).resolve().parent.parent / "logs"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "from_response_annotated.jpg"
    try:
        with open(out_path, "wb") as f:
            f.write(base64.b64decode(b64))
        print("Saved annotated image to", out_path)
    except Exception as e:
        print("Failed to save annotated image:", e)
else:
    print("No annotated_image_base64 in response")

print("annotated_image_path:", data.get("annotated_image_path"))
print("annotated_image_cloud_url:", data.get("annotated_image_cloud_url"))
print("operator_log:", data.get("operator_log"))

# If annotated_image_cloud_url is null, check env/CLOUDINARY configuration.
if not data.get("annotated_image_cloud_url"):
    print("\nCloudinary upload did not run or failed. To enable Cloudinary uploads, set one of the following in your environment:")
    print("- CLOUDINARY_URL='cloudinary://<api_key>:<api_secret>@<cloud_name>'")
    print("or set the individual variables: CLOUDINARY_CLOUD_NAME, CLOUDINARY_API_KEY, CLOUDINARY_API_SECRET")
    print("Then restart the FastAPI server and run this script again.")
