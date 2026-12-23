// Show a local file in an <img> before it is uploaded. The object URL is
// released when the image goes away or shows another file.
export function preview(img: HTMLImageElement, file: File) {
  let url = URL.createObjectURL(file);
  img.src = url;
  return {
    update(next: File) {
      if (next === file) return;
      URL.revokeObjectURL(url);
      file = next;
      url = URL.createObjectURL(next);
      img.src = url;
    },
    destroy() {
      URL.revokeObjectURL(url);
    },
  };
}
