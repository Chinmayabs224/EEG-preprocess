import boto3
import os

def download_s3_folder(bucket_name, s3_folder, local_dir):
    """
    Downloads all files from an S3 folder to a local directory.
    """
    # Ask the user for their AWS credentials at runtime
    print("Please enter your AWS Credentials to access the bucket.")
    access_key = input("AWS Access Key ID: ").strip()
    secret_key = input("AWS Secret Access Key: ").strip()

    session = boto3.Session(
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name='us-east-1'
    )
    s3 = session.client('s3')
    
    # Create a reusable paginator to handle folders with >1000 files
    paginator = s3.get_paginator('list_objects_v2')
    
    # Ensure the S3 folder path ends with a slash for correct prefix matching
    if not s3_folder.endswith('/'):
        s3_folder += '/'

    for page in paginator.paginate(Bucket=bucket_name, Prefix=s3_folder):
        # 'Contents' contains the list of objects in the current page
        if 'Contents' not in page:
            print(f"No files found in {s3_folder}")
            return

        for obj in page['Contents']:
            key = obj['Key']
            
            # 1. Handle the local file path
            # We strip the s3_folder prefix to recreate the structure locally
            relative_path = os.path.relpath(key, s3_folder)
            local_file_path = os.path.join(local_dir, relative_path)
            
            # 2. Skip directory markers in S3 (objects ending in '/')
            if key.endswith('/'):
                continue

            # 3. Create local directories if they don't exist
            local_file_dir = os.path.dirname(local_file_path)
            if not os.path.exists(local_file_dir):
                os.makedirs(local_file_dir)

            # 4. Download the file
            print(f"Downloading: {key} -> {local_file_path}")
            s3.download_file(bucket_name, key, local_file_path)

# ── Shared S3 client factory ──────────────────────────────────────
def _get_s3():
    import os
    ACCESS_KEY = os.environ.get("AWS_ACCESS_KEY_ID", "")
    SECRET_KEY = os.environ.get("AWS_SECRET_ACCESS_KEY", "")
    if not ACCESS_KEY or not SECRET_KEY:
        raise EnvironmentError(
            "Set AWS credentials as environment variables:\n"
            "  $env:AWS_ACCESS_KEY_ID='AKIA...'\n"
            "  $env:AWS_SECRET_ACCESS_KEY='your-secret'"
        )
    session = boto3.Session(
        aws_access_key_id=ACCESS_KEY,
        aws_secret_access_key=SECRET_KEY,
        region_name='ap-south-1'
    )
    return session.client('s3'), 'eeg-preprocess-storage'

def _download_prefix(s3, bucket, s3_prefix, local_dir):
    paginator = s3.get_paginator('list_objects_v2')
    os.makedirs(local_dir, exist_ok=True)
    downloaded = 0
    for page in paginator.paginate(Bucket=bucket, Prefix=s3_prefix):
        if 'Contents' not in page:
            print(f"  No files found at s3://{bucket}/{s3_prefix}")
            return 0
        for obj in page['Contents']:
            key = obj['Key']
            if key.endswith('/'): continue
            filename   = os.path.basename(key)
            local_path = os.path.join(local_dir, filename)
            print(f"  Downloading: {filename} → {local_path}")
            s3.download_file(bucket, key, local_path)
            downloaded += 1
    return downloaded

# ── Download original 8 report graphs ────────────────────────────
def download_report_graphs(local_dir="./report_graphs"):
    """Downloads s3://eeg-preprocess-storage/report_graphs/ → local_dir"""
    s3, bucket = _get_s3()
    n = _download_prefix(s3, bucket, 'report_graphs/', local_dir)
    print(f"\n✓ Downloaded {n} plot(s) to: {os.path.abspath(local_dir)}/")

# ── Download 3 enhanced panel-ready graphs ────────────────────────
def download_enhanced_graphs(local_dir="./enhanced_report_graphs"):
    """Downloads s3://eeg-preprocess-storage/enhanced_report_graphs/ → local_dir"""
    s3, bucket = _get_s3()
    n = _download_prefix(s3, bucket, 'enhanced_report_graphs/', local_dir)
    print(f"\n✓ Downloaded {n} enhanced plot(s) to: {os.path.abspath(local_dir)}/")

# ── Usage ─────────────────────────────────────────────────────────
print("=== Downloading original report graphs ===")
download_report_graphs(local_dir="./report_graphs")

print("\n=== Downloading enhanced panel-ready graphs ===")
download_enhanced_graphs(local_dir="./enhanced_report_graphs")