
import os
import pandas as pd
from email import policy
from email.parser import BytesParser

# Dataset folders
HAM_FOLDER = "dataset/raw/easy_ham_2"
SPAM_FOLDER = "dataset/raw/spam_2"


def extract_email_text(file_path):
    """Extract email text with safe character encoding."""

    try:
        with open(file_path, "rb") as file:
            message = BytesParser(policy=policy.default).parse(file)

        body_parts = []

        def decode_part(part):
            payload = part.get_payload(decode=True)

            if payload is None:
                content = part.get_payload()
                return content if isinstance(content, str) else ""

            charset = part.get_content_charset()

            if charset:
                try:
                    return payload.decode(charset, errors="replace")
                except (LookupError, UnicodeError):
                    pass

            # Fallback when the declared encoding is invalid
            return payload.decode("utf-8", errors="replace")

        if message.is_multipart():
            for part in message.walk():

                if part.get_content_type() == "text/plain":
                    if part.get_content_disposition() == "attachment":
                        continue

                    content = decode_part(part)

                    if content.strip():
                        body_parts.append(content)

        else:
            if message.get_content_type() == "text/plain":
                content = decode_part(message)

                if content.strip():
                    body_parts.append(content)

        return "\n".join(body_parts).strip()

    except Exception as error:
        print(f"Could not read {file_path}: {error}")
        return ""



def load_emails(folder, label):
    """Load emails and assign their labels."""

    emails = []

    for filename in os.listdir(folder):
        file_path = os.path.join(folder, filename)

        if os.path.isfile(file_path):
            text = extract_email_text(file_path)

            if text:
                emails.append({
                    "text": text,
                    "label": label
                })

    return emails


# Load legitimate and spam emails
ham_emails = load_emails(HAM_FOLDER, 0)
spam_emails = load_emails(SPAM_FOLDER, 1)

# Combine datasets
all_emails = ham_emails + spam_emails

# Create DataFrame
df = pd.DataFrame(all_emails)

# Remove duplicates and missing values
df.dropna(inplace=True)
df.drop_duplicates(subset="text", inplace=True)

# Save CSV
os.makedirs("dataset/processed", exist_ok=True)

df.to_csv(
    "dataset/processed/emails.csv",
    index=False
)

# Display results
print("\nDataset preprocessing completed!")
print("Total emails:", len(df))
print("\nClass distribution:")
print(df["label"].value_counts())
print("\nSaved to dataset/processed/emails.csv")
