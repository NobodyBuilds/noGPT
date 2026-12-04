from datasets import load_dataset

MAX_BYTES = 100 * 1024 * 1024

dataset = load_dataset(
    "HuggingFaceFW/fineweb-edu",
    name="sample-10BT",
    split="train",
    streaming=True
)

written = 0

with open("data.txt", "wb") as f:
    for item in dataset:
        text = item["text"].strip()

        if len(text) < 200:
            continue

        data = (text + "\n\n").encode("utf-8")

        if written + len(data) > MAX_BYTES:
            break

        f.write(data)
        written += len(data)

        print(
            f"\rDownloaded: {written / 1024**2:.2f} MB",
            end="",
            flush=True
        )

print("\nDataset ready!")