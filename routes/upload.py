import os, uuid, boto3, botocore
from fastapi import APIRouter, UploadFile, HTTPException

# ─── CONFIG ──────────────────────────────────────────────────
PROVIDER      = os.getenv("STORAGE_PROVIDER", "s3").lower()
BUCKET        = os.getenv("STORAGE_BUCKET")
REGION        = os.getenv("AWS_REGION", "us-east-1")

MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT")

print(MINIO_ENDPOINT)

# Credential fall-through
MINIO_ACCESS  = (os.getenv("MINIO_ACCESS_KEY")
                 or os.getenv("MINIO_ROOT_USER")
                 or os.getenv("AWS_ACCESS_KEY_ID"))
MINIO_SECRET  = (os.getenv("MINIO_SECRET_KEY")
                 or os.getenv("MINIO_ROOT_PASSWORD")
                 or os.getenv("AWS_SECRET_ACCESS_KEY"))

if not BUCKET:
    raise RuntimeError("STORAGE_BUCKET not set")

# ─── CLIENT ──────────────────────────────────────────────────
if PROVIDER == "minio":
    s3 = boto3.client(
        "s3",
        endpoint_url=MINIO_ENDPOINT,
        aws_access_key_id=MINIO_ACCESS,
        aws_secret_access_key=MINIO_SECRET,
        region_name=REGION,
    )
else:  # AWS
    s3 = boto3.client("s3", region_name=REGION)

router = APIRouter(prefix="/upload", tags=["upload"])

def ensure_bucket_exists():
    """Ensure bucket exists in MinIO (noop on AWS)"""
    if PROVIDER == "minio":
        try:
            s3.head_bucket(Bucket=BUCKET)
        except botocore.exceptions.ClientError:
            try:
                s3.create_bucket(Bucket=BUCKET)
            except Exception as e:
                print(f"Warning: Could not create bucket {BUCKET}: {e}")

@router.post("/echo")
async def echo_upload(file: UploadFile):
    # Ensure bucket exists on first request
    ensure_bucket_exists()

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")

    ext = os.path.splitext(file.filename)[1] or ""
    key = f"uploads/{uuid.uuid4()}{ext}"

    try:
        s3.put_object(
            Bucket=BUCKET,
            Key=key,
            Body=data,
            ContentType=file.content_type or "application/octet-stream",
            ACL='public-read'
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Upload error: {exc}")

    if PROVIDER == "minio":
        # Extract the port from MINIO_ENDPOINT (e.g., "http://127.0.0.1:9000")
        import urllib.parse
        parsed = urllib.parse.urlparse(MINIO_ENDPOINT)
        base_host = f"{parsed.scheme}://{parsed.hostname}"
        # Assume MinIO console runs on port 51978 (or extract from config if needed)
        console_port = "51978"
        url = f"{base_host}:{console_port}/api/v1/buckets/{BUCKET}/objects/download?preview=true&prefix={urllib.parse.quote(key, safe='')}&version_id=null"
    else:
        # Generate pre-signed URL for direct download (expires in 5 minutes = 300 seconds)
        try:
            url = s3.generate_presigned_url(
                'get_object',
                Params={
                    'Bucket': BUCKET, 
                    'Key': key,
                    'ResponseContentDisposition': 'inline'
                },
                ExpiresIn=300  # 5 minutes
            )
        except Exception as e:
            # Fallback to standard S3 URL if pre-signed URL generation fails
            url = f"https://{BUCKET}.s3.{REGION}.amazonaws.com/{key}"

    
    response = {
        "filename": file.filename,
        "content_type": file.content_type or "application/octet-stream",
        "size_bytes": len(data),
        "url": url,
    }
    
    print(f"File uploaded: {response}")

    return response
