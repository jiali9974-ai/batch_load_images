from .batch_load_images import BatchLoadImages

NODE_CLASS_MAPPINGS = {
    "BatchLoadImages": BatchLoadImages,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BatchLoadImages": "批量加载图像(文件夹)",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
