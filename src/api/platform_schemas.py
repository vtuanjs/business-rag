from pydantic import BaseModel


class UploadedFileResponse(BaseModel):
    path: str
