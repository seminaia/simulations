import os
import zipfile
from io import BytesIO
from PIL import Image

input_file = "MTE 532- XRD.goodnotes"
output_gn = "MTE 532- XRD_compressed.goodnotes"  
pdf_out_dir = "extracted_pdfs"

assert os.path.abspath(input_file) != os.path.abspath(output_gn), "Input and output filenames must be different!"

os.makedirs(pdf_out_dir, exist_ok=True)
img_bytes = 0
pdf_bytes = 0

with zipfile.ZipFile(input_file, 'r') as zin, zipfile.ZipFile(output_gn, 'w', zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        data = zin.read(item.filename)
        lower = item.filename.lower()

        if lower.endswith('.pdf'):
            pdf_bytes += len(data)
            out_path = os.path.join(pdf_out_dir, os.path.basename(item.filename))
            with open(out_path, 'wb') as f:
                f.write(data)
            zout.writestr(item, data)

        elif lower.endswith(('.jpg', '.jpeg', '.png', '.webp')):
            img_bytes += len(data)
            img = Image.open(BytesIO(data))
            img.thumbnail((1600, 1600))
            buf = BytesIO()
            if lower.endswith('.png'):
                img.save(buf, format='PNG', optimize=True)
            else:
                img = img.convert('RGB')
                img.save(buf, format='JPEG', quality=70, optimize=True)
            zout.writestr(item, buf.getvalue())

        else:
            zout.writestr(item, data)

print(f"Original size: {os.path.getsize(input_file) / 1e6:.1f} MB")
print(f"Embedded images: {img_bytes / 1e6:.1f} MB | Embedded PDFs: {pdf_bytes / 1e6:.1f} MB")
print(f"New .goodnotes size: {os.path.getsize(output_gn) / 1e6:.1f} MB")
