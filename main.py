
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from html import escape
from pathlib import Path

from fastapi import (
    FastAPI,
    Depends,
    HTTPException,
    Query,
    UploadFile,
    File,
    Form,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select, func
from sqlalchemy.orm import Session

from . import wordpress
from .ai_engine import answer as ai_answer
from .config import (
    ROOT,
    ADMIN_USERNAME,
    ADMIN_PASSWORD,
    SECRET_KEY,
    ai_enabled,
    wordpress_enabled,
    ALLOWED_ORIGINS,
)
from .database import Base, engine, get_db, SessionLocal
from .models import Place, PlaceImage, AuditLog
from .recommendation import recommend
from .schemas import (
    LoginInput,
    PlaceCreate,
    PlaceUpdate,
    PlaceOut,
    RecommendationInput,
    ChatInput,
)
from .security import create_token, require_admin
from .seed import seed_places


FRONTEND = ROOT / "frontend"
IMAGE_STORAGE_DIR = ROOT / "data" / "uploads" / "images"
MAX_IMAGE_SIZE = 8 * 1024 * 1024

ALLOWED_IMAGE_TYPES = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
}


def safe_image_path(filename: str) -> Path:
    """فقط نام فایل را می‌پذیرد و از دسترسی به مسیرهای دیگر جلوگیری می‌کند."""
    safe_name = Path(filename).name
    return IMAGE_STORAGE_DIR / safe_name


def valid_image_signature(content: bytes, mime_type: str) -> bool:
    """امضای واقعی فایل را با نوع اعلام‌شده بررسی می‌کند."""
    if mime_type == "image/jpeg":
        return content.startswith(b"\xff\xd8\xff")

    if mime_type == "image/png":
        return content.startswith(b"\x89PNG\r\n\x1a\n")

    if mime_type == "image/webp":
        return (
            len(content) >= 12
            and content.startswith(b"RIFF")
            and content[8:12] == b"WEBP"
        )

    return False


def image_data(image: PlaceImage) -> dict:
    return {
        "id": image.id,
        "place_id": image.place_id,
        "url": f"/media/{Path(image.file_path).name}",
        "original_filename": image.original_filename,
        "mime_type": image.mime_type,
        "source_type": image.source_type,
        "approved": image.approved,
        "active": image.active,
        "is_primary": image.is_primary,
        "alt_text": image.alt_text,
        "caption": image.caption,
        "sort_order": image.sort_order,
        "created_at": (
            image.created_at.isoformat()
            if image.created_at
            else ""
        ),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    IMAGE_STORAGE_DIR.mkdir(parents=True, exist_ok=True)

    Base.metadata.create_all(bind=engine)

    db = SessionLocal()
    try:
        seed_places(db)
    finally:
        db.close()

    yield


app = FastAPI(
    title="Rahgard API",
    description="هسته پلتفرم گردشگری ره‌گرد",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Authorization", "Content-Type"],
)

app.mount(
    "/assets",
    StaticFiles(directory=FRONTEND / "assets"),
    name="assets",
)

IMAGE_STORAGE_DIR.mkdir(parents=True, exist_ok=True)

app.mount(
    "/media",
    StaticFiles(directory=IMAGE_STORAGE_DIR),
    name="media",
)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(FRONTEND / "index.html")


@app.get("/admin", include_in_schema=False)
def admin_page():
    return FileResponse(FRONTEND / "admin.html")


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "app": "Rahgard",
        "ai_configured": ai_enabled(),
        "wordpress_configured": wordpress_enabled(),
    }


# -------------------------
# Public places
# -------------------------

@app.get("/api/places", response_model=list[PlaceOut])
def list_places(
    search: str = Query(default="", max_length=120),
    province: str = Query(default="", max_length=120),
    category: str = Query(default="", max_length=100),
    featured: bool | None = None,
    db: Session = Depends(get_db),
):
    query = select(Place).where(Place.approved.is_(True))

    if search.strip():
        term = f"%{search.strip()}%"
        query = query.where(
            (Place.name.ilike(term))
            | (Place.province.ilike(term))
            | (Place.category.ilike(term))
            | (Place.short_description.ilike(term))
        )

    if province.strip():
        query = query.where(
            Place.province.ilike(f"%{province.strip()}%")
        )

    if category.strip():
        query = query.where(Place.category == category.strip())

    if featured is not None:
        query = query.where(Place.featured.is_(featured))

    return list(
        db.scalars(
            query.order_by(
                Place.featured.desc(),
                Place.name.asc(),
            )
        ).all()
    )


@app.get("/api/places/{place_id}", response_model=PlaceOut)
def get_place(place_id: int, db: Session = Depends(get_db)):
    place = db.get(Place, place_id)

    if not place or not place.approved:
        raise HTTPException(
            status_code=404,
            detail="مقصد پیدا نشد.",
        )

    return place


@app.get("/api/places/{place_id}/images")
def public_place_images(
    place_id: int,
    db: Session = Depends(get_db),
):
    place = db.get(Place, place_id)

    if not place or not place.approved:
        raise HTTPException(
            status_code=404,
            detail="مقصد پیدا نشد.",
        )

    images = db.scalars(
        select(PlaceImage)
        .where(
            PlaceImage.place_id == place_id,
            PlaceImage.approved.is_(True),
            PlaceImage.active.is_(True),
        )
        .order_by(
            PlaceImage.is_primary.desc(),
            PlaceImage.sort_order.asc(),
            PlaceImage.id.asc(),
        )
    ).all()

    return [image_data(item) for item in images]


# -------------------------
# Recommendations and AI chat
# -------------------------

@app.post("/api/recommendations")
def recommendations(
    payload: RecommendationInput,
    db: Session = Depends(get_db),
):
    items = recommend(
        db,
        payload.destination,
        payload.interests,
    )

    return {
        "items": [
            {
                "place": PlaceOut.model_validate(
                    item["place"]
                ).model_dump(),
                "reasons": item["reasons"],
            }
            for item in items
        ],
        "note": (
            "این پیشنهادها از بانک اطلاعاتی ره‌گرد انتخاب شده‌اند؛ "
            "هزینه، ساعت و شرایط متغیر را پیش از سفر استعلام کن."
        ),
    }


@app.post("/api/chat")
def chat(
    payload: ChatInput,
    db: Session = Depends(get_db),
):
    suggestions = recommend(
        db,
        payload.destination,
        payload.interests,
        limit=10,
    )

    context = [
        PlaceOut.model_validate(
            item["place"]
        ).model_dump()
        for item in suggestions
    ]

    preferences = {
        "destination": payload.destination,
        "budget": payload.budget,
        "interests": payload.interests,
    }

    try:
        reply = ai_answer(
            payload.message,
            context,
            preferences,
        )
        mode = "ai"

    except Exception as exc:
        if str(exc) != "AI_NOT_CONFIGURED":
            print(
                f"AI request failed: {type(exc).__name__}"
            )

        if context:
            names = "، ".join(
                p["name"] for p in context[:4]
            )

            reply = (
                "موتور هوش مصنوعی فعلاً در دسترس نیست، "
                "اما از بانک اطلاعاتی ره‌گرد می‌توانم کمک بگیرم. "
                f"این مقصدها برای بررسی موجودند: {names}. "
                "برای پیشنهاد دقیق‌تر نام مقصد و علاقه‌مندی‌هایت را بگو. "
                "قیمت و ساعت بازدید در این نسخه زنده استعلام نمی‌شود."
            )
        else:
            reply = (
                "در حال حاضر موتور هوش مصنوعی فعال نیست و مقصد "
                "تأییدشده‌ای متناسب با درخواست پیدا نکردم. "
                "نام شهر یا نوع تجربه مورد علاقه‌ات را بنویس."
            )

        mode = "fallback"

    return {
        "reply": reply,
        "mode": mode,
    }


# -------------------------
# Admin helpers
# -------------------------

def log_action(
    db: Session,
    action: str,
    entity_id: int | None,
    details: str,
):
    db.add(
        AuditLog(
            action=action,
            entity_type="place",
            entity_id=entity_id,
            details=details[:500],
        )
    )


# -------------------------
# Admin login
# -------------------------

@app.post("/api/admin/login")
def admin_login(payload: LoginInput):
    import hmac

    if not ADMIN_PASSWORD:
        raise HTTPException(
            status_code=503,
            detail="رمز مدیر در .env تنظیم نشده است.",
        )

    if SECRET_KEY in (
        "CHANGE_ME_BEFORE_USE",
        "",
        None,
    ):
        raise HTTPException(
            status_code=503,
            detail="ابتدا SECRET_KEY را در فایل .env تغییر بده.",
        )

    ok_user = hmac.compare_digest(
        payload.username,
        ADMIN_USERNAME,
    )

    ok_password = hmac.compare_digest(
        payload.password,
        ADMIN_PASSWORD,
    )

    if not (ok_user and ok_password):
        raise HTTPException(
            status_code=401,
            detail="نام کاربری یا رمز عبور اشتباه است.",
        )

    return {
        "access_token": create_token("admin"),
        "token_type": "bearer",
    }


@app.get("/api/admin/stats")
def admin_stats(
    _: str = Depends(require_admin),
    db: Session = Depends(get_db),
):
    total = db.scalar(
        select(func.count(Place.id))
    ) or 0

    approved = db.scalar(
        select(func.count(Place.id)).where(
            Place.approved.is_(True)
        )
    ) or 0

    pending = total - approved

    demo = db.scalar(
        select(func.count(Place.id)).where(
            Place.is_demo.is_(True)
        )
    ) or 0

    return {
        "total_places": total,
        "approved_places": approved,
        "pending_places": pending,
        "demo_places": demo,
        "ai_configured": ai_enabled(),
        "wordpress_configured": wordpress_enabled(),
    }


# -------------------------
# Admin place management
# -------------------------

@app.get(
    "/api/admin/places",
    response_model=list[PlaceOut],
)
def admin_list_places(
    _: str = Depends(require_admin),
    db: Session = Depends(get_db),
):
    return list(
        db.scalars(
            select(Place).order_by(
                Place.created_at.desc()
            )
        ).all()
    )


@app.post(
    "/api/admin/places",
    response_model=PlaceOut,
)
def create_place(
    payload: PlaceCreate,
    _: str = Depends(require_admin),
    db: Session = Depends(get_db),
):
    item = Place(
        **payload.model_dump(),
        is_demo=False,
    )

    db.add(item)
    db.flush()

    log_action(
        db,
        "create",
        item.id,
        f"ایجاد مقصد: {item.name}",
    )

    db.commit()
    db.refresh(item)

    return item


@app.patch("/api/admin/places/{place_id}")
def update_place(
    place_id: int,
    payload: PlaceUpdate,
    _: str = Depends(require_admin),
    db: Session = Depends(get_db),
):
    item = db.get(Place, place_id)

    if not item:
        raise HTTPException(
            status_code=404,
            detail="مقصد پیدا نشد.",
        )

    for key, value in payload.model_dump(
        exclude_unset=True
    ).items():
        setattr(item, key, value)

    item.is_demo = False
    item.updated_at = datetime.now(timezone.utc)

    log_action(
        db,
        "update",
        item.id,
        f"ویرایش مقصد: {item.name}",
    )

    db.commit()
    db.refresh(item)

    return item


@app.delete("/api/admin/places/{place_id}")
def delete_place(
    place_id: int,
    _: str = Depends(require_admin),
    db: Session = Depends(get_db),
):
    item = db.get(Place, place_id)

    if not item:
        raise HTTPException(
            status_code=404,
            detail="مقصد پیدا نشد.",
        )

    image_files = [
        safe_image_path(image.file_path)
        for image in item.images
    ]

    log_action(
        db,
        "delete",
        item.id,
        f"حذف مقصد: {item.name}",
    )

    db.delete(item)
    db.commit()

    for image_file in image_files:
        try:
            image_file.unlink(missing_ok=True)
        except OSError:
            pass

    return {
        "ok": True,
        "message": "مقصد حذف شد.",
    }


# -------------------------
# Admin image management
# -------------------------

@app.post("/api/admin/places/{place_id}/images")
async def upload_place_image(
    place_id: int,
    file: UploadFile = File(...),
    alt_text: str = Form(default=""),
    caption: str = Form(default=""),
    _: str = Depends(require_admin),
    db: Session = Depends(get_db),
):
    place = db.get(Place, place_id)

    if not place:
        raise HTTPException(
            status_code=404,
            detail="مقصد پیدا نشد.",
        )

    mime_type = (file.content_type or "").lower()

    if mime_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=400,
            detail="فقط تصاویر JPG، PNG و WEBP مجاز هستند.",
        )

    content = await file.read(MAX_IMAGE_SIZE + 1)

    if not content:
        raise HTTPException(
            status_code=400,
            detail="فایل انتخاب‌شده خالی است.",
        )

    if len(content) > MAX_IMAGE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="حجم تصویر نباید بیشتر از ۸ مگابایت باشد.",
        )

    if not valid_image_signature(content, mime_type):
        raise HTTPException(
            status_code=400,
            detail="محتوای فایل با فرمت اعلام‌شده مطابقت ندارد.",
        )

    extension = ALLOWED_IMAGE_TYPES[mime_type]
    filename = f"{uuid.uuid4().hex}{extension}"
    destination = safe_image_path(filename)

    original_filename = (
        (file.filename or "image")
        .replace("\\", "/")
        .split("/")[-1][:255]
    )

    try:
        destination.write_bytes(content)

        image = PlaceImage(
            place_id=place.id,
            file_path=filename,
            original_filename=original_filename,
            mime_type=mime_type,
            source_type="upload",
            approved=False,
            active=True,
            is_primary=False,
            alt_text=alt_text.strip()[:300],
            caption=caption.strip()[:500],
        )

        db.add(image)
        db.flush()

        log_action(
            db,
            "image_upload",
            place.id,
            f"آپلود تصویر برای مقصد {place.name}",
        )

        db.commit()
        db.refresh(image)

        return {
            "ok": True,
            "message": "تصویر با موفقیت آپلود شد و در انتظار تأیید مدیر است.",
            "image": image_data(image),
        }

    except Exception:
        db.rollback()
        destination.unlink(missing_ok=True)
        raise

    finally:
        await file.close()


@app.get("/api/admin/places/{place_id}/images")
def admin_list_place_images(
    place_id: int,
    _: str = Depends(require_admin),
    db: Session = Depends(get_db),
):
    place = db.get(Place, place_id)

    if not place:
        raise HTTPException(
            status_code=404,
            detail="مقصد پیدا نشد.",
        )

    images = db.scalars(
        select(PlaceImage)
        .where(PlaceImage.place_id == place_id)
        .order_by(
            PlaceImage.is_primary.desc(),
            PlaceImage.created_at.desc(),
        )
    ).all()

    return [image_data(item) for item in images]


@app.patch("/api/admin/images/{image_id}")
def update_place_image(
    image_id: int,
    payload: dict,
    _: str = Depends(require_admin),
    db: Session = Depends(get_db),
):
    image = db.get(PlaceImage, image_id)

    if not image:
        raise HTTPException(
            status_code=404,
            detail="تصویر پیدا نشد.",
        )

    allowed_fields = {
        "approved",
        "active",
        "is_primary",
        "alt_text",
        "caption",
        "sort_order",
    }

    if not payload or not set(payload).issubset(
        allowed_fields
    ):
        raise HTTPException(
            status_code=400,
            detail="اطلاعات ارسالی نامعتبر است.",
        )

    for field in ("approved", "active", "is_primary"):
        if field in payload and type(payload[field]) is not bool:
            raise HTTPException(
                status_code=400,
                detail=f"مقدار {field} باید true یا false باشد.",
            )

    if "sort_order" in payload:
        if type(payload["sort_order"]) is not int:
            raise HTTPException(
                status_code=400,
                detail="ترتیب نمایش باید عدد صحیح باشد.",
            )

    if "alt_text" in payload:
        if not isinstance(payload["alt_text"], str):
            raise HTTPException(
                status_code=400,
                detail="متن جایگزین نامعتبر است.",
            )
        image.alt_text = payload["alt_text"].strip()[:300]

    if "caption" in payload:
        if not isinstance(payload["caption"], str):
            raise HTTPException(
                status_code=400,
                detail="توضیح تصویر نامعتبر است.",
            )
        image.caption = payload["caption"].strip()[:500]

    if "sort_order" in payload:
        image.sort_order = payload["sort_order"]

    if "approved" in payload:
        image.approved = payload["approved"]

    if "active" in payload:
        image.active = payload["active"]

    if "is_primary" in payload:
        if payload["is_primary"]:
            image.is_primary = True
        else:
            image.is_primary = False

    if image.is_primary and (
        not image.approved or not image.active
    ):
        raise HTTPException(
            status_code=400,
            detail="تصویر اصلی باید تأییدشده و فعال باشد.",
        )

    if image.is_primary:
        other_images = db.scalars(
            select(PlaceImage).where(
                PlaceImage.place_id == image.place_id,
                PlaceImage.id != image.id,
            )
        ).all()

        for other in other_images:
            other.is_primary = False

        place = db.get(Place, image.place_id)
        if place:
            place.image_url = (
                f"/media/{Path(image.file_path).name}"
            )

    elif not image.approved or not image.active:
        image.is_primary = False

        place = db.get(Place, image.place_id)
        if place and place.image_url == (
            f"/media/{Path(image.file_path).name}"
        ):
            place.image_url = ""

    log_action(
        db,
        "image_update",
        image.place_id,
        f"تغییر وضعیت تصویر شماره {image.id}",
    )

    db.commit()
    db.refresh(image)

    return {
        "ok": True,
        "image": image_data(image),
    }


@app.delete("/api/admin/images/{image_id}")
def delete_place_image(
    image_id: int,
    _: str = Depends(require_admin),
    db: Session = Depends(get_db),
):
    image = db.get(PlaceImage, image_id)

    if not image:
        raise HTTPException(
            status_code=404,
            detail="تصویر پیدا نشد.",
        )

    place = db.get(Place, image.place_id)
    image_file = safe_image_path(image.file_path)

    if image.is_primary and place:
        place.image_url = ""

    log_action(
        db,
        "image_delete",
        image.place_id,
        f"حذف تصویر شماره {image.id}",
    )

    db.delete(image)
    db.commit()

    try:
        image_file.unlink(missing_ok=True)
    except OSError:
        pass

    return {
        "ok": True,
        "message": "تصویر حذف شد.",
    }


# -------------------------
# Admin logs and WordPress
# -------------------------

@app.get("/api/admin/logs")
def admin_logs(
    _: str = Depends(require_admin),
    db: Session = Depends(get_db),
):
    rows = list(
        db.scalars(
            select(AuditLog)
            .order_by(AuditLog.created_at.desc())
            .limit(50)
        ).all()
    )

    return [
        {
            "id": item.id,
            "action": item.action,
            "entity_id": item.entity_id,
            "details": item.details,
            "created_at": (
                item.created_at.isoformat()
                if item.created_at
                else ""
            ),
        }
        for item in rows
    ]


@app.get("/api/admin/wordpress/test")
async def wordpress_test(
    _: str = Depends(require_admin),
):
    return await wordpress.test_connection()


@app.post("/api/admin/wordpress/draft")
async def wordpress_draft(
    payload: dict,
    _: str = Depends(require_admin),
):
    title = str(
        payload.get("title", "")
    ).strip()

    content = str(
        payload.get("content", "")
    ).strip()

    if not title or not content:
        raise HTTPException(
            status_code=400,
            detail="عنوان و متن پیش‌نویس الزامی است.",
        )

    if len(title) > 180 or len(content) > 20000:
        raise HTTPException(
            status_code=400,
            detail="طول عنوان یا متن بیش از حد مجاز است.",
        )

    safe_title = escape(title)

    safe_content = (
        "<p>"
        + "</p><p>".join(
            escape(content).splitlines()
        )
        + "</p>"
    )

    try:
        result = await wordpress.create_draft(
            safe_title,
            safe_content,
        )

        return {
            "ok": True,
            **result,
        }

    except RuntimeError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )

    except Exception:
        raise HTTPException(
            status_code=502,
            detail="ساخت پیش‌نویس در وردپرس ناموفق بود.",
        )
