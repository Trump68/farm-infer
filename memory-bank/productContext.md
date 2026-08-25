# Product Context

Stylograph answers: «какой типографский стиль у текстового фрагмента на странице документа?»

Typical pipeline:
1. PDF → page PNG at DPI 150
2. External detector/VLM provides bboxes
3. Stylograph returns bold/italic/underline/size per bbox

Used by downstream layout/format checkers (e.g. format_check).
