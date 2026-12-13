(() => {
  "use strict";

  const introDemo = document.querySelector("#intro-demo");
  if (introDemo) {
    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
    // Enable autoplay only after checking the visitor's motion preference.
    if (!reducedMotion.matches) {
      introDemo.muted = true;
      introDemo.autoplay = true;
      introDemo.play().catch(() => {
        // Native controls remain available when the browser blocks autoplay.
      });
    }
    reducedMotion.addEventListener("change", (event) => {
      if (event.matches) {
        introDemo.autoplay = false;
        introDemo.pause();
      }
    });
  }

  const datasets = window.BLPR_DATASETS || {};
  const svgNamespace = "http://www.w3.org/2000/svg";
  const colors = {
    vehicle: "#74d5ff",
    plate: "#ffe16a",
    character: "#7bf0b8",
    text: "#ffe16a",
  };
  const dialog = document.querySelector("#sample-dialog");
  const detail = document.querySelector("#sample-detail");
  const boxToggle = document.querySelector("#sample-boxes");
  let currentDataset = "A";
  let currentIndex = 0;
  let opener = null;

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = window.BLPR_I18N?.translateText(text) || text;
    return node;
  }

  function isSpanish() {
    return document.documentElement.lang.startsWith("es");
  }

  function sampleAlt(sample, key) {
    if (!isSpanish()) return sample.alt || sample.caption || "BLPR dataset sample";
    const id = String(sample.id || "").replace(/^[A-D]-/, "");
    return ({
      A: `Escena urbana real de La Paz, ${id}, con anotaciones de vehículos y placas mediante bounding boxes.`,
      B: `Imagen sintética de BLPR-B con un vehículo y una placa boliviana.`,
      C: `Recorte de una placa boliviana ${id} con anotaciones de caracteres.`,
      D: `Escena urbana anonimizada ${id} con metadatos de captura.`,
    })[key] || `Muestra ${id} del dataset BLPR.`;
  }

  function sampleCaption(sample, key) {
    if (!isSpanish()) return sample.caption;
    if (key === "A") {
      const match = sample.caption?.match(/^(.+?) · (\d+) cars? · (\d+) plates?$/);
      if (match) {
        const cars = Number(match[2]);
        const plates = Number(match[3]);
        return `${match[1]} · ${cars} ${cars === 1 ? "vehículo" : "vehículos"} · ${plates} ${plates === 1 ? "placa" : "placas"}`;
      }
    }
    if (key === "C") {
      const match = sample.caption?.match(/^(.+?) · (\d+) annotations$/);
      if (match) return `${match[1]} · ${match[2]} anotaciones`;
    }
    return window.BLPR_I18N?.translateText(sample.caption) || sample.caption;
  }

  function svgElement(tag, attributes = {}) {
    const node = document.createElementNS(svgNamespace, tag);
    for (const [key, value] of Object.entries(attributes)) {
      node.setAttribute(key, String(value));
    }
    return node;
  }

  // Boxes and the image share one coordinate system, including on resize.
  function annotationOverlay(sample, detailed) {
    const width = Number(sample.width) || 1;
    const height = Number(sample.height) || 1;
    const svg = svgElement("svg", {
      viewBox: `0 0 ${width} ${height}`,
      preserveAspectRatio: "xMidYMid meet",
      "aria-hidden": "true",
      focusable: "false",
      class: `annotation-overlay${detailed ? " is-detailed" : ""}`,
    });
    const displayWidth = Math.max(1, Math.min(window.innerWidth - (window.innerWidth <= 760 ? 50 : 100), 1028, window.innerHeight * 0.58 * width / height));
    const fontSize = detailed ? Math.max(width / displayWidth * 13, 11) : Math.max(width / 65, 11);
    const labelHeight = fontSize * 1.5;

    for (const box of sample.boxes || []) {
      const coordinates = [box.x, box.y, box.width, box.height].map(Number);
      if (!coordinates.every(Number.isFinite) || coordinates[2] <= 0 || coordinates[3] <= 0) continue;
      const [x, y, boxWidth, boxHeight] = coordinates;
      const kind = Object.hasOwn(colors, box.kind) ? box.kind : "plate";
      const px = x * width;
      const py = y * height;
      const pw = boxWidth * width;
      const ph = boxHeight * height;
      svg.append(svgElement("rect", {
        x: px, y: py, width: pw, height: ph,
        fill: "none", stroke: colors[kind], "stroke-width": detailed ? 2 : 1.5,
        "vector-effect": "non-scaling-stroke",
        class: `annotation-box kind-${kind}`,
      }));

      if (detailed && box.label) {
        const label = window.BLPR_I18N?.translateText(String(box.label)) || String(box.label);
        const labelWidth = Math.min(width, Math.max(labelHeight, label.length * fontSize * 0.62 + fontSize));
        const labelX = Math.max(0, Math.min(px, width - labelWidth));
        const labelY = Math.max(0, py >= labelHeight ? py - labelHeight : py);
        const group = svgElement("g", { class: `annotation-label kind-${kind}` });
        group.append(svgElement("rect", {
          x: labelX, y: labelY, width: labelWidth, height: labelHeight,
          fill: colors[kind], rx: fontSize * 0.15,
        }));
        const text = svgElement("text", {
          x: labelX + fontSize * 0.45, y: labelY + labelHeight * 0.72,
          fill: "#363636", "font-size": fontSize, "font-weight": "700",
          "font-family": "Arial, sans-serif",
        });
        text.textContent = label;
        group.append(text);
        svg.append(group);
      }
    }
    return svg;
  }

  function sampleImage(sample, { detailed = false, eager = false, dataset = currentDataset } = {}) {
    const wrapper = element("span", detailed ? "detail-image" : "sample-image");
    const img = element("img");
    img.src = sample.src;
    img.alt = sampleAlt(sample, dataset);
    img.width = sample.width;
    img.height = sample.height;
    img.loading = eager ? "eager" : "lazy";
    img.decoding = "async";
    if (eager) img.fetchPriority = "high";
    wrapper.style.aspectRatio = `${sample.width} / ${sample.height}`;
    wrapper.style.setProperty("--sample-ratio", sample.width / sample.height);
    wrapper.append(img);
    if (sample.boxes?.length) wrapper.append(annotationOverlay(sample, detailed));
    return wrapper;
  }

  function renderDetail() {
    const samples = datasets[currentDataset]?.samples || [];
    const sample = samples[currentIndex];
    if (!sample || !detail) return;
    const title = sample.title || sample.id;
    const viewpoint = title.match(/^(Viewpoint variant) (\d+)$/);
    const localizedTitle = viewpoint
      ? `${window.BLPR_I18N?.translateText(viewpoint[1]) || viewpoint[1]} ${viewpoint[2]}`
      : window.BLPR_I18N?.translateText(title) || title;
    document.querySelector("#sample-title").textContent = `BLPR-${currentDataset} · ${localizedTitle}`;
    const of = window.BLPR_I18N?.translateText("of") || "of";
    document.querySelector("#sample-counter").textContent = `${currentIndex + 1} ${of} ${samples.length}`;
    detail.replaceChildren(sampleImage(sample, { detailed: true, eager: true }));
    if (sample.caption && currentDataset !== "D") detail.append(element("p", "detail-caption", sampleCaption(sample, currentDataset)));

    if (sample.metadata?.length) {
      const metadata = element("dl", "sample-metadata");
      for (const item of sample.metadata) {
        const pair = element("div");
        pair.append(element("dt", "", item.label), element("dd", "", item.value));
        metadata.append(pair);
      }
      detail.append(metadata);
    }

    if (sample.boxes?.length) {
      const counts = new Map();
      for (const box of sample.boxes) {
        const label = String(box.label || box.kind || "object");
        counts.set(label, (counts.get(label) || 0) + 1);
      }
      const labels = [...counts].map(([label, count]) => {
        if (!isSpanish()) return `${label} × ${count}`;
        if (label === "car") return `${count === 1 ? "vehículo" : "vehículos"} × ${count}`;
        if (label === "plate") return `${count === 1 ? "placa" : "placas"} × ${count}`;
        return `${window.BLPR_I18N?.translateText(label) || label} × ${count}`;
      }).join(" · ");
      const prefix = window.BLPR_I18N?.translateText("Ground-truth annotations:") || "Ground-truth annotations:";
      detail.append(element("p", "sample-labels", `${prefix} ${labels}`));
    }

    if (boxToggle) {
      boxToggle.disabled = !sample.boxes?.length;
      const control = boxToggle.closest("[data-annotation-control]");
      if (control) control.hidden = !sample.boxes?.length;
      detail.classList.toggle("annotations-hidden", !boxToggle.checked);
    }
    document.querySelector("#sample-prev").disabled = samples.length < 2;
    document.querySelector("#sample-next").disabled = samples.length < 2;
  }

  function openSample(key, index, button) {
    if (!dialog) return;
    currentDataset = key;
    currentIndex = index;
    opener = button;
    if (boxToggle) boxToggle.checked = true;
    renderDetail();
    dialog.showModal();
    document.documentElement.classList.add("dialog-open");
    document.querySelector("#sample-close").focus();
  }

  function moveSample(offset) {
    const total = datasets[currentDataset]?.samples.length || 0;
    if (!total) return;
    currentIndex = (currentIndex + offset + total) % total;
    renderDetail();
  }

  function card(sample, key, index) {
    const button = element("button", "sample-card");
    button.type = "button";
    const label = isSpanish() ? `Ampliar muestra BLPR-${key}, ${index + 1}` : `Enlarge BLPR-${key} sample ${index + 1}: ${sample.alt || sample.caption || sample.id}`;
    button.setAttribute("aria-label", label);
    button.setAttribute("aria-haspopup", "dialog");
    button.append(sampleImage(sample, { dataset: key }));
    button.addEventListener("click", () => openSample(key, index, button));
    return button;
  }

  function renderGalleries() {
    for (const [key, dataset] of Object.entries(datasets)) {
      const gallery = document.querySelector(`#gallery-${key}`);
      if (gallery) {
        gallery.replaceChildren();
        const samples = dataset.samples || [];
        gallery.hidden = samples.length === 0;
        samples.forEach((sample, index) => gallery.append(card(sample, key, index)));
      }
      const stats = document.querySelector(`#stats-${key}`);
      if (stats && dataset.stats?.length) {
        stats.replaceChildren();
        for (const stat of dataset.stats) {
          const pair = element("div");
          pair.append(element("dt", "", stat.value), element("dd", "", stat.label));
          stats.append(pair);
        }
      }
    }
  }
  renderGalleries();
  document.addEventListener("blpr:languagechange", () => {
    renderGalleries();
    if (dialog?.open) {
      opener = document.querySelector(`#gallery-${currentDataset} .sample-card:nth-child(${currentIndex + 1})`);
      renderDetail();
    }
  });

  if (dialog) {
    window.addEventListener("resize", () => { if (dialog.open) renderDetail(); });
    document.querySelector("#sample-close")?.addEventListener("click", () => dialog.close());
    document.querySelector("#sample-prev")?.addEventListener("click", () => moveSample(-1));
    document.querySelector("#sample-next")?.addEventListener("click", () => moveSample(1));
    boxToggle?.addEventListener("change", () => detail?.classList.toggle("annotations-hidden", !boxToggle.checked));
    dialog.addEventListener("keydown", (event) => {
      if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
      if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
        event.preventDefault();
        moveSample(event.key === "ArrowLeft" ? -1 : 1);
      }
    });
    dialog.addEventListener("close", () => {
      document.documentElement.classList.remove("dialog-open");
      if (opener?.isConnected) opener.focus({ preventScroll: true });
    });
  }

  const header = document.querySelector(".site-header");
  const menuToggle = document.querySelector("#menu-toggle");
  const navigation = document.querySelector("#site-nav");
  const navSections = [...(navigation?.querySelectorAll("a[href^='#']") || [])]
    .map(link => ({ link, section: document.getElementById(link.hash.slice(1)) }))
    .filter(entry => entry.section);
  let pendingSection = null;
  let settleFrame = 0;
  let scrollFrame = 0;

  function activateSection(id) {
    for (const { link, section } of navSections) {
      if (section.id === id) link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    }
  }

  function updateActiveSection() {
    scrollFrame = 0;
    if (!navSections.length) return;
    // Expanding the mobile menu changes the header geometry, not the user's
    // reading position. Keep the current item until the menu closes.
    if (header?.classList.contains("nav-open")) return;
    if (pendingSection) {
      activateSection(pendingSection);
      return;
    }
    // Match the anchor landing position, rather than whichever large section
    // happens to overlap an arbitrary viewport band first.
    const headerBottom = header?.getBoundingClientRect().bottom || 0;
    const anchorOffset = parseFloat(getComputedStyle(document.documentElement).scrollPaddingTop) || 0;
    const activationLine = Math.max(headerBottom + 24, anchorOffset) + 2;
    let active = navSections[0];
    for (const entry of navSections) {
      if (entry.section.getBoundingClientRect().top <= activationLine) active = entry;
    }
    if (window.scrollY > 0 && window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 2) {
      active = navSections[navSections.length - 1];
    }
    activateSection(active.section.id);
  }

  function scheduleActiveSection() {
    if (!scrollFrame) scrollFrame = requestAnimationFrame(updateActiveSection);
  }

  function finishNavigation() {
    pendingSection = null;
    cancelAnimationFrame(settleFrame);
    settleFrame = 0;
  }

  function selectNavigationTarget(id) {
    finishNavigation();
    pendingSection = id;
    activateSection(id);
    const target = document.getElementById(id);
    const initialY = window.scrollY;
    let previousY = window.scrollY;
    let stableFrames = 0;
    let moved = false;
    // Ignore stale scrollend events from mobile-menu layout changes. Release
    // this navigation only once its destination is reached or its own motion
    // has settled; a delayed smooth-scroll start must not clear the new item.
    function checkSettled() {
      stableFrames = Math.abs(window.scrollY - previousY) < 0.5 ? stableFrames + 1 : 0;
      moved ||= Math.abs(window.scrollY - initialY) >= 0.5;
      previousY = window.scrollY;
      const padding = parseFloat(getComputedStyle(document.documentElement).scrollPaddingTop) || 0;
      const margin = parseFloat(getComputedStyle(target).scrollMarginTop) || 0;
      const maxScroll = Math.max(0, document.documentElement.scrollHeight - window.innerHeight);
      const destination = Math.max(0, Math.min(maxScroll, window.scrollY + target.getBoundingClientRect().top - padding - margin));
      if (Math.abs(window.scrollY - destination) <= 2 || (moved && stableFrames >= 3)) finishNavigation();
      else settleFrame = requestAnimationFrame(checkSettled);
    }
    settleFrame = requestAnimationFrame(checkSettled);
  }

  function resumeScrollTracking() {
    finishNavigation();
    scheduleActiveSection();
  }
  function setMenu(open, returnFocus = false) {
    header?.classList.toggle("nav-open", open);
    menuToggle?.setAttribute("aria-expanded", String(open));
    if (returnFocus) menuToggle?.focus();
    scheduleActiveSection();
  }
  menuToggle?.addEventListener("click", () => setMenu(menuToggle.getAttribute("aria-expanded") !== "true"));
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && header?.classList.contains("nav-open")) setMenu(false, true);
  });
  navigation?.addEventListener("click", (event) => {
    const link = event.target.closest("a[href^='#']");
    if (!link) return;
    event.preventDefault();
    setMenu(false);
    const target = document.getElementById(link.hash.slice(1));
    if (!target) return;
    selectNavigationTarget(target.id);
    if (location.hash !== link.hash) history.pushState(null, "", link.hash);
    target?.scrollIntoView({ block: "start" });
    const heading = target?.querySelector("h1, h2") || target;
    if (heading) {
      if (!heading.hasAttribute("tabindex")) heading.setAttribute("tabindex", "-1");
      heading.focus({ preventScroll: true });
    }
  });
  const mobileQuery = window.matchMedia("(max-width: 760px)");
  mobileQuery.addEventListener("change", () => setMenu(false));

  window.addEventListener("scroll", scheduleActiveSection, { passive: true });
  window.addEventListener("resize", resumeScrollTracking);
  window.addEventListener("load", scheduleActiveSection);
  window.addEventListener("hashchange", resumeScrollTracking);
  window.addEventListener("popstate", resumeScrollTracking);
  window.addEventListener("wheel", resumeScrollTracking, { passive: true });
  window.addEventListener("touchstart", resumeScrollTracking, { passive: true });
  window.addEventListener("pointerdown", resumeScrollTracking, { passive: true });
  document.addEventListener("keydown", (event) => {
    if (!dialog?.open && ["ArrowUp", "ArrowDown", "PageUp", "PageDown", "Home", "End", " "].includes(event.key)) {
      resumeScrollTracking();
    }
  });
  scheduleActiveSection();

  const copyButton = document.querySelector("#copy-citation");
  copyButton?.addEventListener("click", async () => {
    const citation = document.querySelector("#bibtex");
    const status = document.querySelector("#copy-status");
    if (!citation || !status) return;
    try {
      if (!navigator.clipboard?.writeText) throw new Error("Clipboard unavailable");
      await navigator.clipboard.writeText(citation.textContent);
      status.textContent = "BibTeX copied to clipboard.";
      copyButton.textContent = "Copied";
      window.setTimeout(() => { copyButton.textContent = "Copy BibTeX"; }, 2500);
    } catch {
      const selection = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents(citation);
      selection?.removeAllRanges();
      selection?.addRange(range);
      status.textContent = "Automatic copying is unavailable. The BibTeX is selected; press Ctrl+C or Command+C to copy.";
    }
  });

})();
