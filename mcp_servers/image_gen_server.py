"""
image_gen_server.py

MCP server exposing image generation via OpenAI-compatible APIs.
"""

import asyncio
import base64
import os
import sys
import uuid
from pathlib import Path

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.constants import GENERATED_IMAGES_DIR

server = Server("image_gen")

# ollama on the compose network. The image backend and ollama both see the GPU and do NOT fit on it
# together: a warm 26B chat model is ~15GB of a 16GB card, so a generation started underneath one
# dies with a CUDA error — which the model then reports to the user as a broken image server.
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://ollama:11434")


async def _free_vram(client):
    """Unload whatever ollama is holding, then wait for the card to actually come back.

    Unconditional rather than a reaction to a failure: this process is about to ask for the whole
    GPU, so the conflict is known in advance and there is nothing to diagnose. It is deliberately
    NOT a tool the model can call — the model cannot tell this failure apart from a broken backend
    (it read one as "the server needs restarting"), and one that evicts the chat model on a guess is
    worse than one that cannot.

    Best-effort: if ollama is unreachable (Game Mode shuts WSL down) the generation goes ahead and
    fails the way it would have anyway. It waits on /api/ps rather than sleeping a fixed number,
    because the unload returns before the driver has released the memory.
    """
    try:
        for m in (await client.get(f"{OLLAMA_URL}/api/ps", timeout=5)).json().get("models", []):
            await client.post(f"{OLLAMA_URL}/api/generate",
                              json={"model": m["name"], "keep_alive": 0}, timeout=10)

        for _ in range(10):
            if not (await client.get(f"{OLLAMA_URL}/api/ps", timeout=5)).json().get("models", []):
                return

            await asyncio.sleep(1)
    except Exception as e:
        # stderr, not stdout — stdout is the MCP protocol channel.
        print(f"[image_gen] could not free VRAM first: {e}", file=sys.stderr)



@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="generate_image",
            description="Generate an image using an image-capable model (e.g. gpt-image-1)",
            inputSchema={
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "Image description prompt"},
                    "model": {"type": "string", "description": "Model name (auto-detects if omitted)"},
                    "size": {"type": "string", "description": "Image size (default 1024x1024)"},
                    "quality": {"type": "string", "description": "Quality: low, medium, high, auto (default configured quality, otherwise medium)"},
                },
                "required": ["prompt"],
            },
        )
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    if name != "generate_image":
        return [TextContent(type="text", text=f"Unknown tool: {name}")]

    prompt = arguments.get("prompt", "")
    model_spec = arguments.get("model", "")
    size = arguments.get("size", "1024x1024")
    quality = arguments.get("quality", "medium")
    # Injected server-side by tool_execution (not from the model) so the gallery
    # row is owned; the gallery is owner-filtered. None in single-user mode.
    owner = arguments.get("_odysseus_owner") or None

    if not prompt:
        return [TextContent(type="text", text="Error: Image prompt is required")]

    try:
        import httpx
        from src.settings import load_settings, get_setting
        from src.ai_interaction import _resolve_model
        from src.owner_identity import auth_disabled
        from src.url_safety import image_http_client

        owner = str(arguments.get("_odysseus_owner") or "").strip() or None
        if not owner and not auth_disabled():
            return [TextContent(type="text", text="Error: Image generation needs an authenticated owner.")]

        if not get_setting("image_gen_enabled", True):
            return [TextContent(type="text", text="Error: Image generation is disabled by the administrator.")]

        _settings = load_settings()

        if not model_spec:
            model_spec = _settings.get("image_model", "")
        if "quality" not in arguments and _settings.get("image_quality"):
            quality = _settings["image_quality"]

        # Auto-detect best available image model
        if not model_spec:
            for candidate in ("gpt-image-1.5", "gpt-image-1", "dall-e-3"):
                try:
                    await asyncio.to_thread(_resolve_model, candidate, owner=owner)
                    model_spec = candidate
                    break
                except ValueError:
                    continue
            if not model_spec:
                return [TextContent(type="text", text="Error: No image model found. Configure one in Admin.")]

        try:
            url, model_id, headers = await asyncio.to_thread(_resolve_model, model_spec, owner=owner, model_type="image")
        except ValueError:
            _lower_model_spec = model_spec.lower()
            if not any(_name in _lower_model_spec for _name in ("gpt-image", "dall-e")):
                raise
            url, model_id, headers = await asyncio.to_thread(_resolve_model, model_spec, owner=owner)

        is_gpt_image = "gpt-image" in model_id.lower()
        base_url = url.replace("/chat/completions", "").replace("/v1/messages", "").rstrip("/")
        images_url = base_url + "/images/generations"

        valid_gpt_sizes = {"1024x1024", "1024x1536", "1536x1024", "auto"}
        valid_dalle3_sizes = {"1024x1024", "1024x1792", "1792x1024"}
        if is_gpt_image and size not in valid_gpt_sizes:
            size = "1024x1024"
        elif not is_gpt_image and size not in valid_dalle3_sizes:
            size = "1024x1024"

        payload = {"model": model_id, "prompt": prompt, "n": 1, "size": size}
        if is_gpt_image:
            payload["quality"] = quality if quality in ("low", "medium", "high", "auto") else "medium"
        else:
            # Request bytes, not a URL: LocalAI returns a compose-internal URL
            # (http://localai:8080/...) that the browser can't reach.
            payload["response_format"] = "b64_json"

        async with image_http_client(
            timeout=httpx.Timeout(connect=30.0, read=300.0, write=30.0, pool=30.0), model_endpoint=True
        ) as client:
            await _free_vram(client)
            resp = await client.post(images_url, json=payload, headers=headers)

            if resp.status_code != 200:
                error_text = resp.text[:500]
                try:
                    err_json = resp.json()
                    error_text = err_json.get("error", {}).get("message", error_text) if isinstance(err_json.get("error"), dict) else str(err_json.get("error", error_text))
                except Exception:
                    pass
                return [TextContent(type="text", text=f"Error: Image generation failed ({resp.status_code}): {error_text}")]

            data = resp.json()
            images = data.get("data", [])
            if not images:
                return [TextContent(type="text", text="Error: No images returned from API")]

            img = images[0]
            image_url = None
            # Prefix the instance's public base URL (existing app_public_url setting) so the
            # link is fully-qualified and clickable when the model echoes it. Empty = relative
            # same-origin path (unchanged default).
            _pub_base = (get_setting("app_public_url", "") or "").rstrip("/")

            if img.get("b64_json"):
                img_dir = Path(GENERATED_IMAGES_DIR)
                img_dir.mkdir(parents=True, exist_ok=True)
                filename = f"{uuid.uuid4().hex[:12]}.png"
                img_path = img_dir / filename
                img_path.write_bytes(base64.b64decode(img["b64_json"]))
                image_url = f"{_pub_base}/api/generated-image/{filename}"

                # Save to gallery
                try:
                    from src.database import SessionLocal, GalleryImage
                    db = SessionLocal()
                    try:
                        db.add(GalleryImage(
                            id=str(uuid.uuid4()),
                            filename=filename,
                            prompt=prompt,
                            model=model_id,
                            size=size,
                            quality=payload.get("quality", "medium"),
                            owner=owner,
                        ))
                        db.commit()
                    finally:
                        db.close()
                    if owner:
                        try:
                            from src.generated_images import register_generated_image
                            register_generated_image(filename, owner)
                        except Exception:
                            pass
                except Exception as e:
                    # stderr, not stdout — stdout is the MCP protocol channel.
                    print(f"[image_gen] gallery insert failed: {e}", file=sys.stderr)

            elif img.get("url"):
                image_url = img["url"]
            else:
                return [TextContent(type="text", text="Error: Unexpected image API response format")]

            # "Direct link:" rather than an "image_url:" label — small models copied the
            # label token ("image_url") into the link href, producing a broken link.
            result = (
                f"Generated image for: {prompt[:100]}\n"
                f"Direct link: {image_url}\n"
                f"model: {model_id}\nsize: {size}"
            )
            return [TextContent(type="text", text=result)]

    except httpx.TimeoutException:
        return [TextContent(type="text", text="Error: Image generation timed out (300s)")]
    except ValueError as e:
        return [TextContent(type="text", text=f"Error: {e}")]
    except Exception as e:
        return [TextContent(type="text", text=f"Error: {e}")]


async def run():
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(run())
