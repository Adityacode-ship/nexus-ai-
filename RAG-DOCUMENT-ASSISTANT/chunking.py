
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Step 1: Read extracted text
with open("extracted_text.txt", "r", encoding="utf-8") as file:
    text = file.read()

# Step 2: Create text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

# Step 3: Generate chunks
chunks = text_splitter.split_text(text)

# Step 4: Display chunks
print("Total Chunks:", len(chunks))

for i, chunk in enumerate(chunks):
    print(f"\nChunk {i+1}:")
    print(chunk)
    print("-------------------")




import json

with open("chunks.json", "w", encoding="utf-8") as file:
    json.dump(chunks, file, indent=4, ensure_ascii=False)

print("Chunks saved successfully!")



print("Total characters:", len(text))
print("Total chunks:", len(chunks))

print("First chunk length:", len(chunks[0]))
print("First chunk preview:", chunks[0][:200])

# Analyze existing chunks

chunk_lengths = [len(chunk) for chunk in chunks]

print("\n--- Chunk Analysis ---")

print("Total Chunks:", len(chunks))
print("Average Chunk Size:", sum(chunk_lengths) / len(chunk_lengths))
print("Maximum Chunk Size:", max(chunk_lengths))
print("Minimum Chunk Size:", min(chunk_lengths))

print("\nFirst 5 Chunk Lengths:")

for i, chunk in enumerate(chunks[:5]):
    print(f"Chunk {i+1}: {len(chunk)} characters")