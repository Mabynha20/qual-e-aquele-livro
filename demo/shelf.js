export const TONES = ["#7B2638", "#1F4A3F", "#3A2F5B", "#EDE3CF", "#5A3B22", "#2B3F6B"];
const SPEED = 0.9;
const MIN_HUNT = 1300;

const reducedMotion = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

export const tone = (book) => book % TONES.length;

export function spine(title, book, tag = "li") {
  const node = document.createElement(tag);
  node.className = `spine spine--${tone(book)}`;
  node.style.setProperty("--h", `${74 + ((book * 37) % 24)}%`);
  node.style.setProperty("--w", `${Math.round(Math.min(64, Math.max(42, 30 + title.length * 0.9)))}px`);
  const text = document.createElement("span");
  text.className = "spine__title";
  text.textContent = title;
  node.append(text);
  return node;
}

export function hunt(stage, books) {
  if (reducedMotion()) return null;
  const track = document.createElement("ul");
  track.className = "shelf__track";
  track.setAttribute("aria-hidden", "true");
  const half = books.map((b) => spine(b.title, b.book));
  track.append(...half, ...half.map((n) => n.cloneNode(true)));
  stage.replaceChildren(track);
  stage.classList.add("is-hunting");

  const halfWidth = track.scrollWidth / 2;
  const loop = track.animate(
    [{ transform: "translateX(0)" }, { transform: `translateX(${-halfWidth}px)` }],
    { duration: halfWidth / SPEED, iterations: Infinity },
  );
  const started = performance.now();

  return {
    stop() {
      loop.cancel();
      stage.classList.remove("is-hunting");
    },
    async land(found) {
      const wait = MIN_HUNT - (performance.now() - started);
      if (wait > 0) await sleep(wait);
      const x = -((loop.currentTime * SPEED) % halfWidth);
      loop.cancel();
      track.style.transform = `translateX(${x}px)`;

      const view = stage.clientWidth;
      const target = [...track.children].find((n) => n.offsetLeft > -x + view * 0.9) ?? track.lastElementChild;
      const node = spine(found.title, found.book);
      node.classList.add("spine--found");
      target.replaceWith(node);

      const to = -(node.offsetLeft + node.offsetWidth / 2 - view / 2);
      const duration = Math.min(2200, Math.max(1100, (x - to) * 1.6));
      await track.animate(
        [{ transform: `translateX(${x}px)` }, { transform: `translateX(calc(50cqi - ${node.offsetLeft + node.offsetWidth / 2}px))` }],
        { duration, easing: "cubic-bezier(.2, .65, .25, 1)", fill: "forwards" },
      ).finished;
      stage.classList.remove("is-hunting");
      node.classList.add("is-out");
      await sleep(700);
    },
  };
}
