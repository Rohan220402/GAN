"""Cleans up photos: rotation, colour profile, size. Reads iPhone HEIC too."""
import io

from PIL import Image, ImageCms, ImageOps
import pillow_heif

pillow_heif.register_heif_opener()
MAX_SIDE = 1536
MAX_BYTES = 40 * 1024 * 1024


class BadPhoto(ValueError):
    pass


def normalise(raw: bytes, max_side: int = MAX_SIDE, lossless: bool = False) -> bytes:
    if len(raw) > MAX_BYTES:
        raise BadPhoto("is larger than 40 MB")
    try:
        im = Image.open(io.BytesIO(raw))
        im.draft("RGB", (max_side, max_side))
        im = ImageOps.exif_transpose(im)
        icc = im.info.get("icc_profile")
        if im.mode in ("RGBA", "LA", "P", "PA"):
            im = im.convert("RGBA")
            white = Image.new("RGBA", im.size, "white")
            im = Image.alpha_composite(white, im).convert("RGB")
        if icc:
            try:
                im = ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(icc)),
                                               ImageCms.createProfile("sRGB"), outputMode="RGB")
            except (ImageCms.PyCMSError, OSError):
                pass  # a broken profile is no reason to refuse the photo
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side), Image.LANCZOS)
    except Exception as e:
        raise BadPhoto("isn't a photo that can be read. Use JPG, PNG, WebP or HEIC") from e
    out = io.BytesIO()
    if lossless:
        im.save(out, "PNG", compress_level=3)
    else:
        im.save(out, "JPEG", quality=93)
    return out.getvalue()
