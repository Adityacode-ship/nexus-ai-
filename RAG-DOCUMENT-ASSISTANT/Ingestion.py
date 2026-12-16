
from pypdf import PdfReader

pdf_path = "E:\Rag Project\RAG-DOCUMENT-ASSISTANT\documents\Introduction_to_Python_Programming-WEB.pdf"

reader = PdfReader(pdf_path, strict=False)

extracted_text = ""

print("Total Pages:", len(reader.pages))

for page_number, page in enumerate(reader.pages):

    try:
        text = page.extract_text()

        if text:
            extracted_text += text + "\n"
            print(f"Page {page_number + 1}: Extracted successfully")
        else:
            print(f"Page {page_number + 1}: No text found")

    except Exception as e:
        print(f"Page {page_number + 1}: Extraction failed: {e}")

print("\nExtracted Text:")
print(extracted_text)

print("\nTotal Characters:", len(extracted_text))

with open("extracted_text.txt", "w", encoding="utf-8") as file:
    file.write(extracted_text)

print("\nText saved successfully!")

