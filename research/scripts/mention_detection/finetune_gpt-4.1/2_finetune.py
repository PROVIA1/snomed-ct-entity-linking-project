"""
Fine-tune GPT-4.1 via OpenAI API.

Usage:
    python 2_finetune.py
    python 2_finetune.py --n_epochs 5 --learning_rate_multiplier 0.5
"""

import argparse
import time
from pathlib import Path

from openai import OpenAI

PROGRAM_PATH = Path(__file__).parent
DATA_PATH = Path("research/data")
MODELS_DIR = Path("research/models") / "finetuned_gpt-4.1"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_TRAINING_FILE = DATA_PATH / "finetune_gpt-4.1_data" / "train.jsonl"
DEFAULT_VALIDATION_FILE = DATA_PATH / "finetune_gpt-4.1_data" / "validation.jsonl"


def upload_file(client: OpenAI, file_path: str) -> str:
    """Upload file to OpenAI."""
    print(f"Uploading {file_path}...")
    with open(file_path, "rb") as f:
        response = client.files.create(file=f, purpose="fine-tune")
    print(f"File uploaded. ID: {response.id}")
    return response.id


def create_fine_tuning_job(
    client: OpenAI,
    training_file_id: str,
    model: str = "gpt-4.1-2025-04-14",
    n_epochs: int = 3,
    validation_file_id: str = None,
    batch_size: str | int = "auto",
    learning_rate_multiplier: str | float = 0.8,
) -> str:
    """Create fine-tuning job with given hyperparameters."""
    print(f"Creating fine-tuning job...")
    print(f"  Model: {model}")
    print(f"  Training file: {training_file_id}")
    print(f"  Epochs: {n_epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Learning rate multiplier: {learning_rate_multiplier}")

    hyperparameters = {"n_epochs": n_epochs}

    if batch_size != "auto":
        hyperparameters["batch_size"] = int(batch_size)

    if learning_rate_multiplier != "auto":
        hyperparameters["learning_rate_multiplier"] = float(learning_rate_multiplier)

    params = {
        "training_file": training_file_id,
        "model": model,
        "hyperparameters": hyperparameters,
    }

    if validation_file_id:
        params["validation_file"] = validation_file_id
        print(f"  Validation file: {validation_file_id}")

    response = client.fine_tuning.jobs.create(**params)
    print(f"Job created. ID: {response.id}")
    return response.id


def monitor_job(client: OpenAI, job_id: str, poll_interval: int = 60):
    """Poll job status until done."""
    print(f"\nMonitoring job {job_id}...")
    print("(Press Ctrl+C to stop monitoring - job will continue in background)\n")

    while True:
        job = client.fine_tuning.jobs.retrieve(job_id)
        status = job.status

        print(f"[{time.strftime('%H:%M:%S')}] Status: {status}")

        if status == "succeeded":
            print(f"\nFine-tuning complete!")
            print(f"Fine-tuned model: {job.fine_tuned_model}")
            return job.fine_tuned_model

        elif status == "failed":
            print(f"\nFine-tuning failed!")
            print(f"Error: {job.error}")
            return None

        elif status == "cancelled":
            print(f"\nFine-tuning cancelled.")
            return None

        time.sleep(poll_interval)


def list_events(client: OpenAI, job_id: str, limit: int = 10):
    """Print recent job events."""
    events = client.fine_tuning.jobs.list_events(fine_tuning_job_id=job_id, limit=limit)
    print(f"\nRecent events for job {job_id}:")
    for event in reversed(events.data):
        print(f"  [{event.created_at}] {event.message}")


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune GPT-4.1",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--training_file", type=str, default=str(DEFAULT_TRAINING_FILE),
                        help="Path to training JSONL file")
    parser.add_argument("--validation_file", type=str, default=str(DEFAULT_VALIDATION_FILE),
                        help="Path to validation JSONL file")
    parser.add_argument("--model", type=str, default="gpt-4.1-2025-04-14",
                        help="Base model to fine-tune")
    parser.add_argument("--n_epochs", type=int, default=3,
                        help="Number of training epochs (no early stopping available)")
    parser.add_argument("--batch_size", type=str, default="auto",
                        help="Batch size ('auto' or integer)")
    parser.add_argument("--learning_rate_multiplier", type=str, default="0.8",
                        help="Learning rate multiplier ('auto' or float)")
    parser.add_argument("--job_id", type=str, default=None,
                        help="Resume monitoring existing job")
    parser.add_argument("--no_monitor", action="store_true",
                        help="Don't monitor after creating job")
    args = parser.parse_args()

    client = OpenAI()  # Uses OPENAI_API_KEY env var

    # If job_id provided, just monitor that job
    if args.job_id:
        list_events(client, args.job_id)
        monitor_job(client, args.job_id)
        return

    # Upload files
    training_file_id = upload_file(client, args.training_file)
    print("Training file uploaded")

    validation_file_id = None
    if args.validation_file:
        validation_file_id = upload_file(client, args.validation_file)
        print("Validation file uploaded")

    # Create job
    job_id = create_fine_tuning_job(
        client,
        training_file_id=training_file_id,
        model=args.model,
        n_epochs=args.n_epochs,
        validation_file_id=validation_file_id,
        batch_size=args.batch_size,
        learning_rate_multiplier=args.learning_rate_multiplier,
    )

    # Save job ID for reference
    with open(MODELS_DIR / "job_id.txt", "w") as f:
        f.write(job_id)
    print(f"Job ID saved to {MODELS_DIR / 'job_id.txt'}")

    # Monitor job
    if not args.no_monitor:
        fine_tuned_model = monitor_job(client, job_id)
        if fine_tuned_model:
            with open(MODELS_DIR / "model_id.txt", "w") as f:
                f.write(fine_tuned_model)
            print(f"Model ID saved to {MODELS_DIR / 'model_id.txt'}")


if __name__ == "__main__":
    main()

# python research/scripts/mention_detection/finetune_gpt-4.1/2_finetune.py