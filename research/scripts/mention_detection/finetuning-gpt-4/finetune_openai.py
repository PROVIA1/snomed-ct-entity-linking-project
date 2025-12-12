"""
OpenAI Fine-tuning Script for Clinical NER
"""

import os
import sys
import time
import argparse
from openai import OpenAI

SYSTEM_PROMPT_INLINE = """You are a clinical named entity recognition system. Identify and mark ALL clinical entities in the text.

Clinical entities include:
- Clinical findings (diseases, disorders, symptoms, signs)
- Procedures (surgeries, treatments, diagnostic tests)
- Body structures (anatomical locations, organs, body parts)

Mark each entity with double square brackets: [[entity]]

Guidelines:
- Mark entities exactly as they appear (preserve spelling/case)
- Mark ALL instances, even if repeated
- Return only the marked text, no explanation""" 

SYSTEM_PROMPT_JSON = """You are a clinical named entity recognition system. Extract ALL clinical entities from the text as a JSON array.

Clinical entities include:
- Clinical findings (diseases, disorders, symptoms, signs)
- Procedures (surgeries, treatments, diagnostic tests)
- Body structures (anatomical locations, organs, body parts)

Return a JSON array where each element has:
- "entity": exact text as it appears
- "start": character start position (0-indexed)
- "end": character end position (exclusive)

Return ONLY the JSON array, no other text."""



def get_client(api_key=None):
    """Get OpenAI client, with clear error if no API key."""
    key = api_key or os.environ.get('OPENAI_API_KEY')
    if not key:
        print("Error: OpenAI API key required.")
        print("  Set OPENAI_API_KEY environment variable, or pass --api-key")
        sys.exit(1)
    return OpenAI(api_key=key)


def upload_file(client, filepath):
    print(f"Uploading {filepath}...")
    with open(filepath, 'rb') as f:
        response = client.files.create(file=f, purpose="fine-tune")
    print(f"  File ID: {response.id}")
    return response.id


def create_finetune_job(
    client, 
    train_file_id, 
    val_file_id=None, 
    model="gpt-4o-mini-2024-07-18", 
    suffix="clinical-ner", 
    n_epochs=3
):
    params = {
        "training_file": train_file_id,
        "model": model,
        "suffix": suffix,
        "hyperparameters": {"n_epochs": n_epochs}
    }
    if val_file_id:
        params["validation_file"] = val_file_id
    
    response = client.fine_tuning.jobs.create(**params)
    print(f"Job ID: {response.id}")
    print(f"Status: {response.status}")
    return response.id


def monitor_job(client, job_id, poll_interval=30):
    """Monitor fine-tuning job. Default 30s poll for active watching."""
    print(f"Monitoring job {job_id}... (Ctrl+C to stop, job continues in background)")
    last_status = None
    
    try:
        while True:
            job = client.fine_tuning.jobs.retrieve(job_id)
            
            if job.status != last_status:
                print(f"[{time.strftime('%H:%M:%S')}] Status: {job.status}")
                last_status = job.status
            
            if job.status == "succeeded":
                print(f"\n✓ Fine-tuning complete!")
                print(f"  Model: {job.fine_tuned_model}")
                print(f"  Trained tokens: {job.trained_tokens}")
                return job.fine_tuned_model
            elif job.status == "failed":
                print(f"\n✗ Failed: {job.error}")
                return None
            elif job.status == "cancelled":
                print(f"\n✗ Cancelled")
                return None
            
            time.sleep(poll_interval)
    except KeyboardInterrupt:
        print(f"\n\nMonitoring stopped. Job {job_id} continues in background.")
        print(f"Resume: python finetune_openai.py monitor {job_id}")
        return None


def test_model(client, model, text, output_format="json"):
    system_prompt = SYSTEM_PROMPT_JSON if output_format == "json" else SYSTEM_PROMPT_INLINE
    
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text}
        ],
        temperature=0
    )
    
    print("Input:", text[:200] + "..." if len(text) > 200 else text)
    print("\nOutput:", response.choices[0].message.content)


def list_jobs(client, limit=10):
    """List recent fine-tuning jobs."""
    jobs = client.fine_tuning.jobs.list(limit=limit)
    for job in jobs.data:
        print(f"\n{job.id}")
        print(f"  Status: {job.status}")
        print(f"  Model: {job.model}")
        if job.fine_tuned_model:
            print(f"  Result: {job.fine_tuned_model}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--api-key', help='OpenAI API key (or set OPENAI_API_KEY)')
    sub = parser.add_subparsers(dest='cmd')
    
    # Upload
    p = sub.add_parser('upload', help='Upload training files')
    p.add_argument('--train', required=True)
    p.add_argument('--val')
    
    # Create job
    p = sub.add_parser('create', help='Create fine-tuning job')
    p.add_argument('--train-file-id', required=True)
    p.add_argument('--val-file-id')
    p.add_argument('--model', default='gpt-4o-mini-2024-07-18')
    p.add_argument('--suffix', default='clinical-ner')
    p.add_argument('--n-epochs', type=int, default=3)
    
    # Monitor
    p = sub.add_parser('monitor', help='Monitor a job')
    p.add_argument('job_id')
    p.add_argument('--interval', type=int, default=30)
    
    # List
    p = sub.add_parser('list', help='List recent jobs')
    p.add_argument('--limit', type=int, default=10)
    
    # Test
    p = sub.add_parser('test', help='Test a fine-tuned model')
    p.add_argument('--model', required=True)
    p.add_argument('--format', choices=['inline', 'json'], default='json')
    p.add_argument('--text', default="Patient has diabetes mellitus and hypertension. Underwent cardiac catheterization.")
    
    # All-in-one
    p = sub.add_parser('run', help='Upload + create + monitor')
    p.add_argument('--train', required=True)
    p.add_argument('--val')
    p.add_argument('--model', default='gpt-4o-mini-2024-07-18')
    p.add_argument('--suffix', default='clinical-ner')
    p.add_argument('--n-epochs', type=int, default=3)
    
    args = parser.parse_args()
    
    if not args.cmd:
        parser.print_help()
        sys.exit(0)
    
    client = get_client(args.api_key if hasattr(args, 'api_key') else None)
    
    if args.cmd == 'upload':
        train_id = upload_file(client, args.train)
        val_id = upload_file(client, args.val) if args.val else None
        print(f"\nNext: python finetune_openai.py create --train-file-id {train_id}" + 
              (f" --val-file-id {val_id}" if val_id else ""))
        
    elif args.cmd == 'create':
        create_finetune_job(
            client, 
            args.train_file_id, 
            args.val_file_id, 
            args.model, 
            args.suffix, 
            args.n_epochs
        )
        
    elif args.cmd == 'monitor':
        monitor_job(client, args.job_id, args.interval)
        
    elif args.cmd == 'list':
        list_jobs(client, args.limit)
        
    elif args.cmd == 'test':
        test_model(client, args.model, args.text, output_format=args.format)
        
    elif args.cmd == 'run':
        train_id = upload_file(client, args.train)
        val_id = upload_file(client, args.val) if args.val else None
        print("\nWaiting for file processing...")
        time.sleep(5)
        job_id = create_finetune_job(
            client, 
            train_id, 
            val_id, 
            args.model, 
            args.suffix, 
            args.n_epochs
        )
        monitor_job(client, job_id)

        # usage
    #   python research/scripts/mention_detection/finetuning/finetune_openai.py run \
    # --train research/data/finetune_data/train_inline.jsonl \
    # --val   research/data/finetune_data/val_inline.jsonl \
    # --model gpt-4o-mini-2024-07-18 \
    # --n-epochs 3
