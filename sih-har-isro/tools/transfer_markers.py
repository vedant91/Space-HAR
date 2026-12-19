"""Print at actual size on A4. Cut on the dotted lines."""
from pathlib import Path
import cv2
from pipeline.transfer import CODES, DICT


def sheet():
    yield '<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="297mm" viewBox="0 0 210 297">'
    yield '<rect width="210" height="297" fill="white"/>'
    yield '<g font-family="sans-serif" fill="#122438">'
    yield '<text x="12" y="16" font-size="7">Space-HAR / Automatic transfer</text>'
    yield '<text x="12" y="26" font-size="4">A4 · Print at 100% · Cut along dotted lines · Keep the white margins</text>'
    for (code, label), y in zip(CODES.items(), (46, 150, 218)):
        size = 60 if code == 13 else 80
        x = 120 if code == 13 else 22
        label_x = 15 if code == 13 else 121
        pad = size*.12
        yield (f'<rect x="{x-pad}" y="{y-pad}" width="{size+2*pad}" height="{size+2*pad}" '
               'stroke="#777" stroke-width=".2" stroke-dasharray="1 2" fill="white"/>')
        yield f'<text x="{label_x}" y="{y+36}" font-size="6">{code} / {label.upper()}</text>'
        yield f'<text x="{label_x}" y="{y+46}" font-size="4">{size} mm black square</text>'
        image = cv2.aruco.generateImageMarker(DICT,code,6)
        yield f'<g transform="translate({x} {y}) scale({size/6})" fill="black" shape-rendering="crispEdges">'
        for j,row in enumerate(image):
            for i,value in enumerate(row):
                if not value:
                    yield f'<rect x="{i}" y="{j}" width="1" height="1"/>'
        yield '</g>'
    yield '</g></svg>'


if __name__ == "__main__":
    Path("docs/transfer-markers.svg").write_text("\n".join(sheet())+"\n")
