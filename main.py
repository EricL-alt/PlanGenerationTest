from PIL import Image, ImageDraw, ImageFont
import numpy as np
import os
from scipy import ndimage
from scipy.ndimage import binary_dilation
import anthropic
import base64

#We don't want it to have room names
#We don't want it to have a black border around it

api_key=YOUR_API_KEY
client = anthropic.Anthropic(api_key=api_key)

conversion = {"1":"Bedroom",
              "2":"Living\nRoom",
              "3":"Kitchen",
              "4":"Bedroom",
              "5":"Bathroom",
              "6":"Closet",
              "7":"Dining\nRoom",
              "8":"Guest\nRoom",
              "9":"Laundry\nRoom"}

def find_png_files(directory=".", exclude_dirs=None):
    png_files = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file!=".DS_Store":
                png_files.append(file)
    return png_files[:(len(png_files))]


BASE_DIR = "/Users/ericliu/PycharmProjects/Plan Recreate/"

os.makedirs(BASE_DIR + "finalOutput", exist_ok=True)

print("outputDrawings files:", find_png_files(BASE_DIR + "outputDrawings"))
print("Plan files:", find_png_files(BASE_DIR + "plans"))
print("Drawing files:", find_png_files(BASE_DIR + "drawings"))


# --- Step 1: Process drawings (clean black lines) ---
for file in find_png_files(BASE_DIR + "drawings"):
    img = Image.open(BASE_DIR + "drawings/" + file)
    pixels = np.array(img, dtype=np.float64)

    # Only keep pixels where ALL channels are below threshold (true black)
    max_rgb = np.max(pixels[:, :, :3], axis=2)
    is_black_line = max_rgb < 100

    # Create clean white canvas
    output = np.full_like(pixels, 255)

    # Make kept pixels pure black
    output[is_black_line] = 0
    # Preserve alpha if present
    if pixels.shape[2] == 4:
        output[:, :, 3] = 255

    result = Image.fromarray(output.astype(np.uint8))
    result = result.resize((200,200))

    draw = ImageDraw.Draw(result)
    w, h = result.size
    border = 5
    draw.rectangle([0, 0, w - 1, h - 1], outline="black", width=border)

    result.save(BASE_DIR + "outputPlans/" + file)
    result.save(BASE_DIR + "outputDrawings/" + file)
    print(f"Cleaned: {file}")


# --- Step 2: Label squares/rectangles in outputDrawings and save to finalOutput ---
for file in find_png_files(BASE_DIR + "outputDrawings"):
    if not file.lower().endswith(('.png', '.jpg', '.jpeg')):
        continue
    img = Image.open(BASE_DIR + "outputDrawings/" + file)
    pixels = np.array(img)

    # Identify black lines
    grayscale = np.mean(pixels, axis=2)
    is_black = grayscale < 100
    print("Before border")
    print(is_black)

    # Add a black border so lines that don't reach edges still form closed regions
    h, w = is_black.shape
    bordered_black = np.zeros((h + 4, w + 4), dtype=bool)
    bordered_black[0:2, :] = True
    bordered_black[-2:, :] = True
    bordered_black[:, 0:2] = True
    bordered_black[:, -2:] = True
    bordered_black[2:-2, 2:-2] = is_black

    # Thicken lines slightly to close small gaps
    bordered_black = binary_dilation(bordered_black, iterations=2)
    print("After border")
    print(is_black)
    # White regions are the enclosed squares/rectangles
    is_white = ~bordered_black

    # Label connected white regions
    labeled_array, num_features = ndimage.label(is_white)
    print(f"{file}: Found {num_features} regions")

    # Create a copy of the image to draw labels on
    labeled_img = img.copy()
    draw = ImageDraw.Draw(labeled_img)

    # Use default font (safe for small images)
    font = ImageFont.load_default()

    # Map labeled_array back to original image coordinates (remove border offset)
    label_crop = labeled_array[2:-2, 2:-2]

    for region_id in range(1, num_features + 1):
        region_mask = label_crop == region_id
        region_size = np.sum(region_mask)

        # Skip very small regions (noise)
        total_pixels = h * w
        if region_size < total_pixels * 0.005:
            continue

        # Get bounding box from region mask
        rows = np.any(region_mask, axis=1)
        cols = np.any(region_mask, axis=0)
        if not np.any(rows) or not np.any(cols):
            continue
        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]
        box_width = cmax - cmin + 1
        box_height = rmax - rmin + 1

        # Get centroid for label placement
        cy, cx = ndimage.center_of_mass(region_mask)
        cx, cy = int(cx), int(cy)

        try:
            label_text = conversion[str(region_id)]
        except KeyError:
            label_text=str(region_id)

        # Get text bounding box for centering
        bbox = draw.textbbox((0, 0), label_text, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]

        # If text doesn't fit, shorten the label
        if text_w > box_width - 4:
            bbox = draw.textbbox((0, 0), label_text, font=font)
            text_w = bbox[2] - bbox[0]
            text_h = bbox[3] - bbox[1]

        if text_w > box_width - 4:
            bbox = draw.textbbox((0, 0), label_text, font=font)
            text_w = bbox[2] - bbox[0]
            text_h = bbox[3] - bbox[1]

        # Draw label centered at centroid
        text_x = cx - text_w // 2
        text_y = cy - text_h // 2

        # Draw a small white background rectangle for readability
        padding = 2
        draw.rectangle(
            [text_x - padding, text_y - padding,
             text_x + text_w + padding, text_y + text_h + padding],
            fill="white"
        )
        draw.text((text_x, text_y), label_text, fill="red", font=font)

    # Save labeled image
    labeled_img.save(BASE_DIR + "finalOutput/" + file)
    print(f"Labeled and saved: {BASE_DIR}finalOutput/{file}")
print("\nAll done! Labeled images are in: " + BASE_DIR + "finalOutput")

# --- Step 3: AI-Refine each labeled plan via Claude Sonnet ---
REFINED_DIR = BASE_DIR + "refinedOutput/"
os.makedirs(REFINED_DIR, exist_ok=True)

for file in find_png_files(BASE_DIR + "finalOutput"):
    try:
        if not file.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue

        labeled_path = BASE_DIR + "finalOutput/" + file
        original_path = BASE_DIR + "drawings/" + file

        print(f"Sending to Claude for refinement: {file}")

        # Read and encode the labeled (Pillow-processed) image
        with open(labeled_path, "rb") as f:
            labeled_data = base64.standard_b64encode(f.read()).decode("utf-8")

        # Read and encode the original drawing
        with open(original_path, "rb") as f:
            original_data = base64.standard_b64encode(f.read()).decode("utf-8")

        with open(BASE_DIR+"images.jpg", "rb") as f:
            example_data = base64.standard_b64encode(f.read()).decode("utf-8")

        # Determine media type
        ext = file.lower().rsplit(".", 1)[-1]
        media_type = "image/png" if ext == "png" else "image/jpeg"

        prompt_text = (
            "Hey, here is a rough floor plan drawing. The first image is the original "
            "hand-drawn floor plan, and the second image is a processed version with "
            "labeled rooms. The third image is an example of what I want in the output. I would like you to attempt to convert this into a clean, "
            "refined architectural plan drawing. Use the original drawing for spatial "
            "reference and proportions, and use the labeled version for room names. "
            "Please produce a clean black-and-white axonometric projection with clearly "
            "labeled rooms, proper wall thickness, and door openings where appropriate. "
            "Return ONLY the SVG code for the floor plan, nothing else."
        )

        message = client.messages.create(
            model="claude-opus-4-20250514",
            max_tokens=4096,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": original_data,
                            },
                        },
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": labeled_data,
                            },
                        },
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": example_data,
                            },
                        },
                        {
                            "type": "text",
                            "text": prompt_text,
                        },
                    ],
                }
            ],
        )

        # Extract the response
        response_text = message.content[0].text
        response_text = response_text.splitlines()
        response_text = response_text[1:-1]
        response_text = "\n".join(response_text)
        print(f"Received response for: {file}")

        svg_filename = file.rsplit(".", 1)[0] + ".svg"
        with open(REFINED_DIR + svg_filename, "w") as f:
            f.write(response_text)
    except FileNotFoundError:
        pass

print("\nAll done! Refined plans are in: " + REFINED_DIR)