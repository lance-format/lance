/* Lance contributor cards.
   Draws a card per contributor on canvas (front and back), the searchable
   roster on community/contributors/, and the card view with save and share.
   Data: community/contributors.json (docs/scripts/contributor_cards.py).
   No dependencies, no build step. */
(function () {
  "use strict";

  // Opening a card moves the address to community/contributors/<id>/, so the
  // page's relative paths are resolved once, against where it was loaded.
  ["LC_DATA", "LC_LOGO", "LC_ROSTER"].forEach(function (k) {
    if (window[k]) window[k] = new URL(window[k], location.href).href;
  });

  var W = 1200, H = 750;                 // card size in card units (1.6 : 1)
  var SILVER = "#C9CDD4", PMC_TEXT = "#8C89FF", CARD_BG = "#14151C";
  // The tiers climb: contributor (plain, contour map) -> maintainer (framed
  // collectible, silver) -> PMC (knight across the whole card, purple foil).
  var FRAME = {
    stops: [[0, "#F1F2F5"], [0.3, "#8E939C"], [0.55, "#DADDE2"], [0.8, "#6E737C"], [1, "#C9CDD4"]],
    text: "#D5D8DE", label: "LANCE MAINTAINER", glow: "201,205,212,"
  };
  var INK = "#0E0C14", INK2 = "#1A1626";
  var BEAM = "#625EFF", BEAM_LIGHT = "#8E8BFF", BEAM_PALE = "#B3B1FF";
  var F_DISPLAY = '"Space Grotesk", "Segoe UI", sans-serif';
  var F_BODY = '"IBM Plex Sans", "Segoe UI", sans-serif';
  var F_MONO = '"Roboto Mono", "SF Mono", monospace';
  var TIER = {
    contributor: { label: "CONTRIBUTOR", bar: "#6E6A85" },
    maintainer: { label: "MAINTAINER", bar: SILVER },
    pmc: { label: "PMC MEMBER", bar: BEAM }
  };

  var DATA = null, BY_ID = {}, AREA = {};
  var logo = null;

  // ------------------------------------------------------------------ utils
  function $(sel, root) { return (root || document).querySelector(sel); }
  function el(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  }
  function pad(n) { return String(n).padStart(4, "0"); }
  function hash(s) {
    var h = 2166136261;
    for (var i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); }
    return h >>> 0;
  }
  function rng(seed) {   // mulberry32
    return function () {
      seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
      var t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function initials(name) {
    var p = name.replace(/[^\p{L}\p{N} ]/gu, " ").trim().split(/\s+/);
    return ((p[0] || "?")[0] + (p.length > 1 ? p[p.length - 1][0] : "")).toUpperCase();
  }
  // "OCT 2025", the way the announcement graphics write dates
  var MONTHS = ["JAN","FEB","MAR","APR","MAY","JUN","JUL","AUG","SEP","OCT","NOV","DEC"];
  function month(iso) {
    var d = iso.split("-");
    return MONTHS[+d[1] - 1] + " " + d[0];
  }
  // when they reached their current tier; "FOUNDING" for the first roster
  function tierDate(card) {
    if (card.founding) return "FOUNDING";
    return card.tier === "pmc" ? card.pmcDate : card.tier === "maintainer" ? card.maintainerDate : "";
  }
  function since(card) {   // their first commit, e.g. "Oct 2025"
    var m = month(card.first);
    return m.charAt(0) + m.slice(1, 3).toLowerCase() + m.slice(3);
  }
  // Every card has its own page, community/contributors/<id>/, which is the
  // roster with that card open and a link preview of it
  // (hooks/contributor_pages.py). Shared links use the canonical site
  // (lance.org), so a link copied from a preview or a mirror still works.
  function cardUrl(card) {
    return (window.LC_SHARE_ROSTER || window.LC_ROSTER) + encodeURIComponent(card.id) + "/";
  }
  // The card in the address: community/contributors/<id>/, or the older ?c=<id>.
  function cardInUrl() {
    var c = new URLSearchParams(location.search).get("c");
    if (c) return c;
    var rest = location.pathname.slice(new URL(window.LC_ROSTER).pathname.length).replace(/\/$/, "");
    return rest && rest.indexOf("/") < 0 ? decodeURIComponent(rest) : "";
  }
  function setUrl(url, replace) {
    try { history[replace ? "replaceState" : "pushState"]({}, "", url || window.LC_ROSTER + "#find"); } catch (e) { /* sandboxed */ }
  }
  function loadImage(src, cors) {
    return new Promise(function (resolve) {
      var img = new Image();
      if (cors) img.crossOrigin = "anonymous";
      img.onload = function () { resolve(img); };
      img.onerror = function () { resolve(null); };
      img.src = src;
    });
  }
  var avatars = {};
  // GitHub profile pictures: the copy the build saved next to the page
  // (community/avatars/), else straight from GitHub; initials if neither loads.
  function remoteAvatar(card, size) {
    return "https://avatars.githubusercontent.com/" + encodeURIComponent(card.login) + "?s=" + (size || 240);
  }
  function avatarSrc(card, size) {
    if (window.LC_ASSETS && window.LC_ASSETS[card.avatar]) return window.LC_ASSETS[card.avatar];
    if (card.avatar) return new URL(card.avatar, new URL(window.LC_DATA, location.href)).href;
    return remoteAvatar(card, size);
  }
  function avatar(card) {
    if (!card.login) return Promise.resolve(null);
    if (!avatars[card.id]) {
      avatars[card.id] = loadImage(avatarSrc(card, 240), true).then(function (img) {
        return img || (card.avatar ? loadImage(remoteAvatar(card, 240), true) : null);
      });
    }
    return avatars[card.id];
  }

  // ------------------------------------------------------------- columns
  // Lance is a columnar format, so a card shows its owner's work as columns:
  // one per part of Lance, always in the same order, each a stack of pages
  // whose height follows how many of their changes landed there.
  var COLS = [["format", "FMT"], ["index", "INDEX"], ["encoding", "ENC"], ["query", "QUERY"],
    ["io", "IO"], ["bindings", "SDK"], ["integrations", "INTEG"], ["docs", "DOCS"], ["infra", "BUILD"]];
  function columns(ctx, card, x0, yTop, x1, yBase, o) {
    o = o || {};
    var gap = o.gap || 14, n = COLS.length;
    var cw = (x1 - x0 - gap * (n - 1)) / n;
    var bh = o.block || 12, bg = 4, maxB = Math.floor((yBase - yTop) / (bh + bg));
    var alpha = o.alpha == null ? 1 : o.alpha;
    COLS.forEach(function (c, i) {
      var x = x0 + i * (cw + gap), v = card.areas[c[0]] || 0;
      var nb = v ? Math.max(1, Math.round(maxB * Math.log(1 + v) / Math.log(1001))) : 0;
      if (!nb) {   // nothing here yet: an empty page
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = "rgba(255,255,255," + 0.16 * alpha + ")";
        ctx.lineWidth = 1.2;
        ctx.strokeRect(x + 0.5, yBase - bh + 0.5, cw - 1, bh - 1);
        ctx.setLineDash([]);
      }
      for (var k = 0; k < nb; k++) {
        var y = yBase - (k + 1) * bh - k * bg;
        var top = k === nb - 1;
        var t = nb > 1 ? k / (nb - 1) : 1;
        ctx.fillStyle = top ? "rgba(179,177,255," + 0.95 * alpha + ")"
          : "rgba(98,94,255," + (0.28 + 0.5 * t) * alpha + ")";
        ctx.fillRect(x, y, cw, bh);
      }
      if (o.labels !== false) {
        ctx.textAlign = "center";
        ctx.font = "500 13px " + F_MONO;
        ctx.fillStyle = "rgba(255,255,255," + (v ? 0.75 : 0.3) * alpha + ")";
        spaced(ctx, c[1], x + cw / 2 - ctx.measureText(c[1]).width / 2 - (c[1].length - 1), yBase + 26, 2);
        if (v) {
          ctx.fillStyle = "rgba(255,255,255," + 0.45 * alpha + ")";
          ctx.fillText(String(v), x + cw / 2, yBase - nb * (bh + bg) - 8);
        }
        ctx.textAlign = "left";
      }
    });
  }

  // ------------------------------------------------------------- drawing
  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }
  function fit(ctx, text, font, size, max) {
    ctx.font = font.replace("%", size + "px");
    while (ctx.measureText(text).width > max && size > 18) {
      size -= 2;
      ctx.font = font.replace("%", size + "px");
    }
    return size;
  }
  function spaced(ctx, text, x, y, spacing, align) {
    var w = 0, i;
    for (i = 0; i < text.length; i++) w += ctx.measureText(text[i]).width + (i ? spacing : 0);
    var cx = align === "right" ? x - w : x;
    for (i = 0; i < text.length; i++) {
      ctx.fillText(text[i], cx, y);
      cx += ctx.measureText(text[i]).width + spacing;
    }
    return w;
  }
  function wrap(ctx, text, x, y, max, lh, lines) {
    var words = text.split(" "), line = "", n = 0;
    for (var i = 0; i < words.length; i++) {
      var test = line ? line + " " + words[i] : words[i];
      if (ctx.measureText(test).width > max && line) {
        if (n === lines - 1) {
          while (ctx.measureText(line + "…").width > max) line = line.slice(0, -1);
          ctx.fillText(line + "…", x, y + n * lh);
          return;
        }
        ctx.fillText(line, x, y + n * lh);
        n++; line = words[i];
      } else line = test;
    }
    ctx.fillText(line, x, y + n * lh);
  }

  function base(ctx, card) {
    ctx.save();
    roundRect(ctx, 0, 0, W, H, 40);
    ctx.clip();
    var g = ctx.createLinearGradient(0, 0, W, H);
    g.addColorStop(0, INK2);
    g.addColorStop(1, INK);
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, W, H);
    // faint grid
    ctx.strokeStyle = "rgba(255,255,255,0.028)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (var x = 60; x < W; x += 60) { ctx.moveTo(x, 0); ctx.lineTo(x, H); }
    for (var y = 60; y < H; y += 60) { ctx.moveTo(0, y); ctx.lineTo(W, y); }
    ctx.stroke();
    // a purple glow from the corner, stronger for higher tiers
    // PMC: a deep purple rising from the lower left, so the logo stays crisp
    var gx = W * 0.08, gy = card.tier === "pmc" ? H * 1.15 : -H * 0.1;
    var glow = ctx.createRadialGradient(gx, gy, 0, gx, gy, W * (card.tier === "pmc" ? 0.85 : 0.75));
    var tint = card.tier === "maintainer" ? "201,205,212," : card.tier === "pmc" ? "58,46,150," : "98,94,255,";
    var a = card.tier === "pmc" ? 0.45 : card.tier === "maintainer" ? 0.13 : 0.12;
    glow.addColorStop(0, "rgba(" + tint + a + ")");
    glow.addColorStop(1, "rgba(" + tint + "0)");
    ctx.fillStyle = glow;
    ctx.fillRect(0, 0, W, H);
  }

  function finish(ctx, card) {
    if (card.tier === "pmc") {
      // foil: a soft iridescent sheen across the card
      var s = ctx.createLinearGradient(0, H, W, 0);
      s.addColorStop(0.15, "rgba(98,94,255,0)");
      s.addColorStop(0.42, "rgba(179,177,255,0.10)");
      s.addColorStop(0.5, "rgba(140,220,255,0.08)");
      s.addColorStop(0.58, "rgba(255,170,230,0.07)");
      s.addColorStop(0.85, "rgba(98,94,255,0)");
      ctx.fillStyle = s;
      ctx.fillRect(0, 0, W, H);
    }
    ctx.restore();
    if (card.tier === "pmc") {   // the purple foil from the PMC graphics, as an edge
      roundRect(ctx, 5, 5, W - 10, H - 10, 36);
      ctx.lineWidth = 10;
      var e = ctx.createLinearGradient(0, 0, W, H);
      e.addColorStop(0, "#A9A6FF"); e.addColorStop(0.35, "#4E4AE6"); e.addColorStop(0.55, "#8C89FF");
      e.addColorStop(0.8, "#3A36C9"); e.addColorStop(1, "#625EFF");
      ctx.strokeStyle = e;
      ctx.stroke();
    }
  }

  // The Lance logo (logo/wide.png: mark + purple wordmark), its baseline at y.
  var LOGO_CROP = [24, 24, 457, 96];
  function brand(ctx, x, y, size, align) {
    var h = size, w = h * LOGO_CROP[2] / LOGO_CROP[3];
    if (align === "right") x -= w;
    if (logo) ctx.drawImage(logo, LOGO_CROP[0], LOGO_CROP[1], LOGO_CROP[2], LOGO_CROP[3], x, y - h * 0.84, w, h);
    return w;
  }

  function tierMark(ctx, card, right, y) {
    var t = TIER[card.tier];
    ctx.font = "500 17px " + F_MONO;
    ctx.fillStyle = "rgba(255,255,255,0.72)";
    var w = spaced(ctx, t.label, right, y, 4, "right");
    var bx = right - w - 56;
    if (card.tier === "pmc") {
      var g = ctx.createLinearGradient(bx, 0, bx + 40, 0);
      g.addColorStop(0, BEAM);
      g.addColorStop(1, BEAM_PALE);
      ctx.fillStyle = g;
      ctx.fillRect(bx, y - 15, 40, 12);
    } else {
      ctx.fillStyle = t.bar;
      ctx.fillRect(bx, y - 15, 40, 12);
    }
  }

  function drawAvatar(ctx, card, img, x, y, s, r) {
    r = r || 16;
    ctx.save();
    roundRect(ctx, x, y, s, s, r);
    ctx.clip();
    if (img) {
      ctx.drawImage(img, x, y, s, s);
    } else {
      var hue = hash(card.id) % 40;
      var g = ctx.createLinearGradient(x, y, x + s, y + s);
      g.addColorStop(0, "hsl(" + (238 + hue) + ",45%,26%)");
      g.addColorStop(1, "hsl(" + (250 + hue) + ",40%,14%)");
      ctx.fillStyle = g;
      ctx.fillRect(x, y, s, s);
      ctx.fillStyle = BEAM_PALE;
      ctx.font = "600 " + Math.round(s * 0.4) + "px " + F_DISPLAY;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(initials(card.name), x + s / 2, y + s / 2 + 2);
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
    }
    ctx.restore();
    roundRect(ctx, x + 0.5, y + 0.5, s - 1, s - 1, r);
    ctx.strokeStyle = "rgba(255,255,255,0.14)";
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }

  // A stand-in for a PMC member's knight until they have one: their photo,
  // large and glowing, on their contour map.
  function standIn(card, img) {
    var c = document.createElement("canvas");
    c.width = 1100; c.height = 1000;
    var o = c.getContext("2d");
    o.fillStyle = "#0D0E14";
    o.fillRect(0, 0, c.width, c.height);
    var g = o.createRadialGradient(600, 470, 0, 600, 470, 560);
    g.addColorStop(0, "rgba(98,94,255,0.42)");
    g.addColorStop(1, "rgba(98,94,255,0)");
    o.fillStyle = g;
    o.fillRect(0, 0, c.width, c.height);
    withDims(c.width, c.height, function () {
      columns(o, card, 90, 140, c.width - 90, c.height - 120, { labels: false, alpha: 0.45, block: 16, gap: 22 });
    });
    var s = 380, x = 600 - s / 2, y = 470 - s / 2;
    o.save();
    o.shadowColor = "rgba(98,94,255,0.7)";
    o.shadowBlur = 80;
    roundRect(o, x, y, s, s, 48);
    o.fillStyle = CARD_BG;
    o.fill();
    o.restore();
    drawAvatar(o, card, img, x, y, s, 48);
    return c;
  }

  var companyLogo = null;   // set by render() just before it draws
  // One size for company logos on every card: PMC fronts draw it beside the
  // Lance logo, maintainer fronts in the Guild row. It matches the Lance logo's
  // height on PMC fronts (LOGO_H there) so the company never outranks Lance.
  // Very wide ones are capped.
  var COMPANY_LOGO_H = 32, COMPANY_LOGO_MAX_W = 310;
  function companyLogoSize(img, maxW) {
    var lh = COMPANY_LOGO_H, lw = lh * img.width / img.height;
    if (lw > maxW) { lw = maxW; lh = lw * img.height / img.width; }
    return [lw, lh];
  }
  var GITHUB_MARK = new Path2D("M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82a7.4 7.4 0 0 1 2-.27c.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8Z");
  function front(ctx, card, img, art) {
    base(ctx, card);
    if (card.tier === "pmc" && !art) art = standIn(card, img);
    if (art) {
      // PMC: the illustration fills the right and fades into the card, as on
      // the maintainer announcement graphics
      // the art is masked so it melts into the card, with no seam
      // the panel keeps the image's full height; if it's wider than the
      // space, the right edge is trimmed so the fade on the left has room
      var aw = Math.min(W * 0.72, H * art.width / art.height), ax = W - aw;
      var off = document.createElement("canvas");
      off.width = Math.round(aw * 1.5); off.height = Math.round(H * 1.5);
      var o = off.getContext("2d");
      o.scale(1.5, 1.5);
      cover(o, art, 0, 0, aw, H, 0, 0.5);
      o.globalCompositeOperation = "destination-in";
      var m = o.createLinearGradient(0, 0, aw * 0.34, 0);
      m.addColorStop(0, "rgba(0,0,0,0)");
      m.addColorStop(0.5, "rgba(0,0,0,0.6)");
      m.addColorStop(1, "rgba(0,0,0,1)");
      o.fillStyle = m;
      o.fillRect(0, 0, aw, H);
      ctx.drawImage(off, ax, 0, aw, H);
      // a purple wash where the art meets the text, so labels stay readable
      var w0 = ax - 240, w1 = ax + aw * 0.26;
      var wash = ctx.createLinearGradient(w0, 0, w1, 0);
      wash.addColorStop(0, "rgba(30,24,78,0)");
      wash.addColorStop(0.42, "rgba(30,24,78,0.6)");
      wash.addColorStop(0.68, "rgba(36,28,96,0.35)");
      wash.addColorStop(1, "rgba(40,32,110,0)");
      ctx.fillStyle = wash;
      ctx.fillRect(w0, 0, w1 - w0, H);
    }
    if (!art) columns(ctx, card, W * 0.52, 190, W - 84, 560);

    var X = 84;
    var LOGO_H = art && companyLogo ? 32 : 42;
    var bw = brand(ctx, X, art && companyLogo ? 112 : 118, LOGO_H);
    if (art && companyLogo) {
      // "Lance × Company", as on the announcement graphics
      ctx.font = "400 26px " + F_BODY;
      ctx.fillStyle = "rgba(255,255,255,0.45)";
      ctx.fillText("×", X + bw + 16, 106);
      // same height as the Lance logo, centred on it
      var sz = companyLogoSize(companyLogo, COMPANY_LOGO_MAX_W), lw = sz[0], lh = sz[1];
      var mid = 112 - LOGO_H * 0.84 + LOGO_H * 0.5;
      ctx.drawImage(companyLogo, X + bw + 46, mid - lh / 2, lw, lh);
    }
    if (art) {
      // beside the photo, like the "● MAINTAINER · JUN 2026" line on the graphics
      ctx.fillStyle = BEAM_LIGHT;
      // with roles, the label moves up to the top of the photo to make room
      var pmcY = card.roles ? 212 : 251;
      ctx.beginPath(); ctx.arc(X + 118 + 34, pmcY - 6, 7, 0, Math.PI * 2); ctx.fill();
      ctx.font = "600 18px " + F_MONO;
      ctx.fillStyle = PMC_TEXT;
      spaced(ctx, "LANCE PMC", X + 118 + 52, pmcY, 3.5);
      if (card.roles) {
        // keep the roles on the plain card, clear of the art fading in on the right
        var rx = X + 118 + 34, room = Math.max(260, Math.min(400, ax + aw * 0.08 - rx - 24));
        ctx.font = "400 17px " + F_BODY;   // the size of the "First commit" labels
        ctx.fillStyle = "rgba(255,255,255,0.7)";
        wrap(ctx, card.roles, rx, pmcY + 34, room, 23, 5);
      }
    } else tierMark(ctx, card, W - 84, 112);
    drawAvatar(ctx, card, img, X, 186, 118);

    var nY = art ? 404 : 432, nameY = art ? 490 : 526;
    ctx.fillStyle = "rgba(255,255,255,0.42)";
    ctx.font = "400 " + (art ? 30 : 54) + "px " + F_MONO;
    spaced(ctx, "No.", X, nY, 2);
    ctx.fillStyle = art ? "rgba(255,255,255,0.8)" : "#FFFFFF";
    ctx.font = "600 " + (art ? 32 : 60) + "px " + F_MONO;
    spaced(ctx, pad(card.no), X + (art ? 76 : 152), nY, art ? 8 : 18);

    var size = fit(ctx, card.name, "700 %" + " " + F_DISPLAY, 60, art ? 470 : 520);
    ctx.fillStyle = "#FFFFFF";
    ctx.fillText(card.name, X, nameY);
    ctx.font = "400 27px " + F_BODY;
    ctx.fillStyle = "rgba(255,255,255,0.62)";
    var tY = nameY + Math.max(44, size * 0.78);
    var tw = ctx.measureText(card.title).width;
    ctx.fillText(card.title, X, tY);
    if (card.affiliation && !(art && companyLogo)) {   // the logo already says it
      ctx.fillStyle = "rgba(255,255,255,0.4)";
      ctx.fillText("  ·  " + card.affiliation, X + tw, tY);
    }

    if (art && card.login) {
      var gy = tY + 42;
      ctx.save();
      ctx.translate(X, gy - 20);
      ctx.scale(22 / 16, 22 / 16);
      ctx.fillStyle = "rgba(255,255,255,0.85)";
      ctx.fill(GITHUB_MARK);
      ctx.restore();
      ctx.font = "500 23px " + F_MONO;
      ctx.fillStyle = "rgba(255,255,255,0.85)";
      ctx.fillText("@" + card.login, X + 34, gy);
    }

    ctx.fillStyle = "rgba(255,255,255,0.12)";
    ctx.fillRect(X, 618, W - 2 * X, 1.5);

    {
      var cols = card.commits
        ? [[since(card), "First commit"], [String(card.releases.length), "Releases"], [String(card.commits), "Commits"]]
        : [[since(card), "Joined the roster"], ["Outside the code", "Where they contribute"]];
      var cx = [X, X + 230, X + 330];
      cols.forEach(function (c, i) {
        ctx.fillStyle = "#FFFFFF";
        ctx.font = "500 25px " + F_MONO;
        ctx.fillText(c[0], cx[i], 672);
        ctx.fillStyle = "rgba(255,255,255,0.45)";
        ctx.font = "400 17px " + F_BODY;
        ctx.fillText(c[1], cx[i], 704);
      });
    }
    ctx.save();
    if (art) { ctx.restore(); finish(ctx, card); return; }   // handle sits under the title instead
    ctx.textAlign = "right";
    ctx.fillStyle = art ? "#FFFFFF" : "rgba(255,255,255,0.75)";
    ctx.font = "500 25px " + F_MONO;
    ctx.fillText(card.login ? "@" + card.login : "lance.org", W - X, 672);
    ctx.fillStyle = art ? "rgba(255,255,255,0.8)" : "rgba(255,255,255,0.45)";
    ctx.font = "400 17px " + F_BODY;
    ctx.fillText(card.login ? "GitHub" : "Contributor", W - X, 704);
    ctx.restore();
    ctx.textAlign = "left";
    finish(ctx, card);
  }

  function back(ctx, card, pmc) {
    base(ctx, card);
    var X = 84;
    brand(ctx, X, 118, 42);
    ctx.textAlign = "right";
    ctx.font = "500 22px " + F_MONO;
    ctx.fillStyle = "rgba(255,255,255,0.5)";
    ctx.fillText("No. " + pad(card.no), W - X, 112);
    ctx.textAlign = "left";

    // left: where their changes land
    ctx.fillStyle = "#FFFFFF";
    fit(ctx, card.name, "600 % " + F_DISPLAY, 40, 470);
    ctx.fillText(card.name, X, 196);
    ctx.font = "400 22px " + F_BODY;
    ctx.fillStyle = "rgba(255,255,255,0.55)";
    ctx.fillText(card.title, X, 232);
    if (card.login) {   // GitHub mark + handle, under the title
      ctx.save();
      ctx.translate(X, 252);
      ctx.scale(19 / 16, 19 / 16);
      ctx.fillStyle = "rgba(255,255,255,0.75)";
      ctx.fill(GITHUB_MARK);
      ctx.restore();
      ctx.font = "500 19px " + F_MONO;
      ctx.fillStyle = "rgba(255,255,255,0.75)";
      ctx.fillText("@" + card.login, X + 30, 268);
    }

    ctx.font = "500 15px " + F_MONO;
    ctx.fillStyle = BEAM_PALE;
    if (!card.commits) {
      spaced(ctx, "OUTSIDE THE CODEBASE", X, 318, 3);
      ctx.font = "400 21px " + F_BODY;
      ctx.fillStyle = "rgba(255,255,255,0.8)";
      wrap(ctx, "Not every contribution is a commit. Lance governance recognizes " +
        "work beyond the code too: design review, community, advocacy and " +
        "the ecosystem around Lance.", X, 356, 480, 30, 5);
    } else spaced(ctx, "WHERE THEIR CHANGES LAND", X, 318, 3);
    var areas = Object.keys(card.areas).map(function (k) { return [k, card.areas[k]]; })
      .sort(function (a, b) { return b[1] - a[1]; }).slice(0, 5);
    var amax = areas.length ? areas[0][1] : 1;
    areas.forEach(function (a, i) {
      var y = 352 + i * 38;
      ctx.font = "400 19px " + F_BODY;
      ctx.fillStyle = "rgba(255,255,255,0.78)";
      ctx.fillText(AREA[a[0]] ? AREA[a[0]].label : a[0], X, y + 6);
      ctx.fillStyle = "rgba(255,255,255,0.08)";
      ctx.fillRect(X + 220, y - 8, 220, 14);
      ctx.fillStyle = i === 0 ? BEAM : "rgba(142,139,255,0.6)";
      ctx.fillRect(X + 220, y - 8, Math.max(4, 220 * a[1] / amax), 14);
      ctx.font = "400 17px " + F_MONO;
      ctx.fillStyle = "rgba(255,255,255,0.5)";
      ctx.fillText(String(a[1]), X + 452, y + 5);
    });

    // right: first and latest change
    var RX = 640, RW = W - X - RX;
    function change(label, c, y) {
      ctx.font = "500 15px " + F_MONO;
      ctx.fillStyle = BEAM_PALE;
      spaced(ctx, label, RX, y, 3);
      ctx.font = "400 16px " + F_MONO;
      ctx.fillStyle = "rgba(255,255,255,0.45)";
      ctx.fillText(c.d + (c.r ? "  ·  " + c.r : "") + (c.pr ? "  ·  #" + c.pr : ""), RX, y + 32);
      ctx.font = "400 21px " + F_BODY;
      ctx.fillStyle = "rgba(255,255,255,0.85)";
      wrap(ctx, c.s.replace(/\s*\(#\d+\)\s*$/, ""), RX, y + 66, RW, 29, 2);
    }
    var latest = card.changes[0];
    if (pmc) {
      ladder(ctx, card, RX, 196, RW);
      if (card.firstChange) change("FIRST CHANGE", card.firstChange, 356);
      else if (card.roles) {
        ctx.font = "500 15px " + F_MONO;
        ctx.fillStyle = BEAM_PALE;
        spaced(ctx, "ECOSYSTEM ROLES", RX, 356, 3);
        ctx.font = "400 21px " + F_BODY;
        ctx.fillStyle = "rgba(255,255,255,0.85)";
        wrap(ctx, card.roles, RX, 392, RW, 29, 4);
      }
    } else {
      change("FIRST CHANGE", card.firstChange, 196);
      if (card.commits > 1) change("LATEST CHANGE", latest, 356);
    }

    // the release ribbon: a bar for every release, lit where they are in it
    if (!card.commits) { finish(ctx, card); return; }
    var top = 586, h = 50, n = DATA.releases.length, gap = 1.2;
    var bw = (W - 2 * X - gap * (n - 1)) / n;
    var lit = {};
    card.releases.forEach(function (i) { lit[i] = 1; });
    ctx.font = "500 15px " + F_MONO;
    ctx.fillStyle = BEAM_PALE;
    spaced(ctx, "RELEASES", X, top - 18, 3);
    ctx.textAlign = "right";
    ctx.fillStyle = "rgba(255,255,255,0.5)";
    ctx.fillText("in " + card.releases.length + " of " + n, W - X, top - 18);
    ctx.textAlign = "left";
    for (var i = 0; i < n; i++) {
      ctx.fillStyle = lit[i] ? BEAM_LIGHT : "rgba(255,255,255,0.07)";
      ctx.fillRect(X + i * (bw + gap), lit[i] ? top : top + h * 0.35, Math.max(bw, 1), lit[i] ? h : h * 0.65);
    }
    ctx.font = "400 15px " + F_MONO;
    ctx.fillStyle = "rgba(255,255,255,0.4)";
    ctx.fillText(DATA.releases[0].tag, X, top + h + 32);
    ctx.textAlign = "right";
    ctx.fillText(DATA.releases[n - 1].tag, W - X, top + h + 32);
    ctx.textAlign = "center";   // where every card's work lives
    ctx.fillStyle = "rgba(255,255,255,0.5)";
    ctx.fillText("github.com/lance-format", W / 2, top + h + 32);
    ctx.textAlign = "left";
    finish(ctx, card);
  }

  // ---------------------------------------------------------- helpers
  function withDims(w, h, fn) {
    var ow = W, oh = H;
    W = w; H = h;
    try { return fn(); } finally { W = ow; H = oh; }
  }
  function cover(ctx, img, x, y, w, h, px, py) {
    var s = Math.max(w / img.width, h / img.height);
    var sw = w / s, sh = h / s;
    ctx.drawImage(img, (img.width - sw) * px, (img.height - sh) * py, sw, sh, x, y, w, h);
  }
  function dots(ctx, x, y, w, h, alpha) {
    ctx.fillStyle = "rgba(98,94,255," + alpha + ")";
    for (var yy = y + 10; yy < y + h; yy += 22) {
      for (var xx = x + 10; xx < x + w; xx += 22) {
        ctx.beginPath(); ctx.arc(xx, yy, 1.4, 0, Math.PI * 2); ctx.fill();
      }
    }
  }
  // Landscape like every other card: the foil frame from the PMC graphics,
  // the knight down the left, name and stats on the right over their map.
  var FOIL = 18, ART_W = 750 - 2 * 18;   // a square panel: the illustrations are near-square
  function foil(ctx) {
    roundRect(ctx, 0, 0, W, H, 40);
    var f = ctx.createLinearGradient(0, 0, W, H);
    FRAME.stops.forEach(function (st) { f.addColorStop(st[0], st[1]); });
    ctx.fillStyle = f;
    ctx.fill();
    ctx.save();
    roundRect(ctx, FOIL, FOIL, W - 2 * FOIL, H - 2 * FOIL, 24);
    ctx.clip();
    ctx.fillStyle = CARD_BG;
    ctx.fillRect(0, 0, W, H);
  }
  function grid(ctx, items, x, y, colW) {
    var slot = 0;
    items.forEach(function (it) {
      var wide = it[3];
      if (wide && slot % 2) slot++;
      var xx = x + (slot % 2) * colW, yy = y + Math.floor(slot / 2) * 66;
      slot += wide ? 2 : 1;
      var room = wide ? colW * 2 : colW;
      ctx.font = "400 15px " + F_MONO;
      ctx.fillStyle = "#A1A1AA";
      spaced(ctx, it[0], xx, yy, 2.2);
      if (it[4]) {   // a logo in place of the text
        var sz = companyLogoSize(it[4], Math.min(COMPANY_LOGO_MAX_W, room - 20)), lw = sz[0], lh = sz[1];
        ctx.drawImage(it[4], xx, yy + 14, lw, lh);
        return;
      }
      ctx.font = "600 " + (it[5] || 23) + "px " + F_DISPLAY;
      ctx.fillStyle = it[2] || "#FAFAF9";
      var v = it[1];
      if (it[5]) { wrap(ctx, v, xx, yy + 32, room - 20, it[5] + 5, 2); return; }   // a smaller row that may wrap
      while (ctx.measureText(v).width > room - 20 && v.length > 4) v = v.slice(0, -2) + "…";
      ctx.fillText(v, xx, yy + 34);
    });
  }
  function framedFront(ctx, card, art, img) {
    foil(ctx);
    var ax = FOIL, ay = FOIL, aw = ART_W, ah = H - 2 * FOIL;
    var RX = ax + aw;
    // the right panel: their map, faint, behind the text
    ctx.save();
    ctx.beginPath(); ctx.rect(RX, 0, W - RX, H); ctx.clip();
    dots(ctx, RX, 0, W - RX, H, 0.07);
    var fade = ctx.createLinearGradient(0, H * 0.2, 0, H * 0.55);
    fade.addColorStop(0, "rgba(20,21,28,0)");
    fade.addColorStop(1, "rgba(20,21,28,0.94)");
    ctx.fillStyle = fade;
    ctx.fillRect(RX, 0, W - RX, H);
    ctx.restore();
    // their summits, in a row under the header
    var sx = RX + 44, sy = 150;
    ctx.font = "500 15px " + F_MONO;
    card.places.map(function (pl) { return { name: pl[0], n: pl[1] }; }).forEach(function (pk) {
      var need = 38 + ctx.measureText(pk.name.toUpperCase()).width + pk.name.length * 3 + ctx.measureText(String(pk.n)).width;
      if (sx + need > W - FOIL - 44) { sx = RX + 44; sy += 34; }
      var y = sy;
      ctx.fillStyle = BEAM_LIGHT;
      ctx.fillRect(sx + 2, y - 8, 13, 13);
      ctx.fillStyle = "rgba(255,255,255,0.82)";
      var w = spaced(ctx, pk.name.toUpperCase(), sx + 28, y + 6, 3);
      ctx.fillStyle = "rgba(255,255,255,0.4)";
      var nw = ctx.measureText(String(pk.n)).width;
      ctx.fillText(String(pk.n), sx + 38 + w, y + 6);
      sx += 38 + w + nw + 28;
    });

    // the knight, or their photo on the map until they have one
    ctx.save();
    ctx.beginPath(); ctx.rect(ax, ay, aw, ah); ctx.clip();
    if (art) {
      cover(ctx, art, ax, ay, aw, ah, 0.6, 0.5);
    } else {
      ctx.fillStyle = "#0D0E14";
      ctx.fillRect(ax, ay, aw, ah);
      var g = ctx.createRadialGradient(ax + aw / 2, ay + ah / 2, 0, ax + aw / 2, ay + ah / 2, aw * 0.75);
      g.addColorStop(0, "rgba(" + FRAME.glow + "0.22)");
      g.addColorStop(1, "rgba(" + FRAME.glow + "0)");
      ctx.fillStyle = g;
      ctx.fillRect(ax, ay, aw, ah);
      dots(ctx, ax, ay, aw, ah, 0.12);
      columns(ctx, card, ax + 50, ay + 70, ax + aw - 50, ay + ah - 60, { labels: false, alpha: 0.4, block: 14, gap: 18 });
      var s = 230;
      ctx.save();
      ctx.shadowColor = "rgba(" + FRAME.glow + "0.45)";
      ctx.shadowBlur = 50;
      roundRect(ctx, ax + aw / 2 - s / 2, ay + ah / 2 - s / 2, s, s, 30);
      ctx.fillStyle = CARD_BG;
      ctx.fill();
      ctx.restore();
      drawAvatar(ctx, card, img, ax + aw / 2 - s / 2, ay + ah / 2 - s / 2, s, 30);
    }
    ctx.restore();
    // a seam of the frame between art and text
    ctx.fillStyle = "rgba(201,205,212,0.5)";
    ctx.fillRect(RX, FOIL, 2, H - 2 * FOIL);

    var X = RX + 44, R = W - FOIL - 44;
    ctx.font = "600 17px " + F_MONO;
    ctx.fillStyle = FRAME.text;
    spaced(ctx, FRAME.label, X, 80, 2.6);

    ctx.fillStyle = "#FAFAF9";
    fit(ctx, card.name, "700 % " + F_DISPLAY, 46, R - X);
    ctx.fillText(card.name, X, 310);
    grid(ctx, [
      ["HANDLE", card.login ? "@" + card.login : "—", null, true],
      ["CLASS", card.title, null, true],
      ["GUILD", card.affiliation || "Lance community", null, true, companyLogo]
    ].concat(card.roles ? [["ECOSYSTEM", card.roles, null, true, null, 19]] : []), X, 372, (R - X) / 2);

    ctx.fillStyle = "rgba(255,255,255,0.1)";
    ctx.fillRect(X, card.roles ? 648 : 628, R - X, 1.5);
    ctx.font = "500 17px " + F_MONO;
    ctx.fillStyle = "rgba(255,255,255,0.5)";
    ctx.fillText("No. " + pad(card.no), X, 682);
    brand(ctx, R, 684, 26, "right");
    ctx.restore();
  }

  // The back: the usual back, in the frame, with the Lance Ladder.
  function framedBack(ctx, card) {
    foil(ctx);
    ctx.save();
    ctx.translate(FOIL, FOIL);
    ctx.scale((W - 2 * FOIL) / W, (H - 2 * FOIL) / H);
    back(ctx, card, true);
    ctx.restore();
    ctx.restore();
  }

  var assets = {};
  function asset(path) {
    if (!path) return Promise.resolve(null);
    if (!assets[path]) {
      var src = (window.LC_ASSETS && window.LC_ASSETS[path]) ||
        new URL(path, new URL(window.LC_DATA, location.href)).href;
      assets[path] = loadImage(src, false);
    }
    return assets[path];
  }
  function chibi(card) { return asset(card.chibi); }
  function dims() { return [1200, 750]; }

  // The Lance Ladder, as on the PMC announcement graphics.
  function ladder(ctx, card, x0, y0, width) {
    ctx.font = "500 15px " + F_MONO;
    ctx.fillStyle = BEAM_PALE;
    spaced(ctx, "THE LANCE LADDER", x0, y0, 3);
    var steps = [["Contributor", card.commits ? since(card) : ""], ["Maintainer", card.maintainerDate || ""], ["PMC", card.pmcDate || ""]];
    if (card.founding) steps[card.tier === "pmc" ? 2 : 1][1] = "FOUNDING";
    var cur = card.tier === "pmc" ? 2 : card.tier === "maintainer" ? 1 : 0;
    var sw = (width - 16) / 3, base = y0 + 112;
    steps.forEach(function (st, i) {
      var x = x0 + i * (sw + 8), h = 64 + i * 14, y = base - h;
      roundRect(ctx, x, y, sw, h, 8);
      if (i === cur) {
        var g = ctx.createLinearGradient(x, y, x + sw, y + h);
        if (cur === 2) { g.addColorStop(0, "#7F7BFF"); g.addColorStop(1, "#4E4AE6"); }
        else { g.addColorStop(0, "#E4E6EA"); g.addColorStop(1, "#8E939C"); }
        ctx.fillStyle = g;
        ctx.fill();
      } else if (i < cur) {
        ctx.fillStyle = "rgba(255,255,255,0.07)";
        ctx.fill();
      } else {   // not yet
        ctx.setLineDash([5, 5]);
        ctx.strokeStyle = "rgba(255,255,255,0.18)";
        ctx.lineWidth = 1.5;
        ctx.stroke();
        ctx.setLineDash([]);
      }
      var on = i === cur, dark = on && cur === 1;
      ctx.font = (on ? "700 22px " : "500 17px ") + F_DISPLAY;
      ctx.fillStyle = dark ? "#14151C" : on ? "#FFFFFF" : i < cur ? "rgba(255,255,255,0.8)" : "rgba(255,255,255,0.35)";
      ctx.fillText(st[0], x + 12, y + (on ? 32 : 26));
      if (st[1] && i <= cur) {
        ctx.font = (on ? "600 13px " : "400 13px ") + F_MONO;
        ctx.fillStyle = dark ? "#14151C" : on ? "#FFFFFF" : "rgba(255,255,255,0.5)";
        ctx.fillText(st[1], x + 12, y + h - 12);
      }
    });
  }

  // Draws one side of a card into a canvas, cssWidth wide.
  function render(canvas, card, side, cssWidth) {
    var d = dims(card);
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    var w = cssWidth || canvas.clientWidth || 600;
    var scale = (w * dpr) / d[0];
    canvas.width = Math.round(d[0] * scale);
    canvas.height = Math.round(d[1] * scale);
    var ctx = canvas.getContext("2d");
    function draw(art, img) {
      ctx.setTransform(scale, 0, 0, scale, 0, 0);
      ctx.clearRect(0, 0, d[0], d[1]);
      withDims(d[0], d[1], function () {
        if (card.tier === "maintainer") {
          if (side === "back") framedBack(ctx, card); else framedFront(ctx, card, art, img);
        } else if (side === "back") back(ctx, card, card.tier === "pmc");
        else front(ctx, card, img, art);
      });
    }
    draw(null, null);
    if (side === "back") return Promise.resolve();
    return Promise.all([chibi(card), avatar(card), asset(card.logo)]).then(function (r) {
      companyLogo = r[2];
      if (r[0] || r[1] || r[2]) draw(r[0], r[1]);
    });
  }


  // ------------------------------------------------------------- directory
  var filter = { q: "", tier: "", all: false, sort: "no" };
  var PAGE = 48;
  function haystack(c) {
    return [c.name, c.login || "", c.title, c.affiliation, c.tier, c.roles || "", c.places.map(function (p) { return p[0]; }).join(" ")]
      .join(" ").toLowerCase();
  }
  function directory() {
    var list = $("[data-lc-list]");
    var cards = DATA.cards.slice().sort(function (a, b) {
      return a.name.localeCompare(b.name, undefined, { sensitivity: "base" });
    });
    var letters = {};
    cards.forEach(function (c) {
      var li = el("li");
      var b = el("button", "lc-row");
      b.type = "button";
      if (c.login) {
        var img = el("img", "lc-row__pic");
        img.loading = "lazy";
        img.alt = "";
        img.src = avatarSrc(c, 64);
        img.onerror = function () { img.replaceWith(el("span", "lc-row__pic lc-row__pic--mono", initials(c.name))); };
        b.appendChild(img);
      } else {
        b.appendChild(el("span", "lc-row__pic lc-row__pic--mono", initials(c.name)));
      }
      b.appendChild(el("span", "lc-row__no", pad(c.no)));
      var who = el("span", "lc-row__who");
      who.appendChild(el("strong", null, c.name));
      if (c.login) who.appendChild(el("span", "lc-dim", "@" + c.login));
      b.appendChild(who);
      b.appendChild(el("span", "lc-row__title", c.title));
      var tag = el("span", "lc-row__tier lc-row__tier--" + c.tier, c.tier === "pmc" ? "PMC" : c.tier === "maintainer" ? "Maintainer" : "");
      b.appendChild(tag);
      b.appendChild(el("span", "lc-row__n", !c.commits ? "Outside the code" : c.commits + (c.commits === 1 ? " commit" : " commits")));
      b.addEventListener("click", function () { open(c); });
      li.appendChild(b);
      li._card = c;
      li._hay = haystack(c);
      var L = (c.name[0] || "#").toUpperCase();
      L = /[A-Z]/.test(L) ? L : "#";
      li._letter = L;
      if (!letters[L]) { letters[L] = li; li.id = "lc-letter-" + L; }
      list.appendChild(li);
    });
    var nav = $("[data-lc-letters]");
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ#".split("").forEach(function (L) {
      var a = el(letters[L] ? "a" : "span", null, L);
      if (letters[L]) a.href = "#lc-letter-" + L;
      nav.appendChild(a);
    });
    var rows = [].slice.call(list.children);   // A to Z, as built
    function sortBy(key) {
      filter.sort = key;
      [].forEach.call($("[data-lc-sort]").children, function (x) { x.classList.toggle("active", x.dataset.sort === key); });
      var order = key === "no" ? rows.slice().sort(function (a, b) { return a._card.no - b._card.no; }) : rows;
      order.forEach(function (li) { list.appendChild(li); });
    }
    $("[data-lc-sort]").addEventListener("click", function (e) {
      var b = e.target.closest("button");
      if (!b || b.dataset.sort === filter.sort) return;
      sortBy(b.dataset.sort);
      apply();
    });
    sortBy(new URLSearchParams(location.search).get("sort") === "name" ? "name" : "no");
    var want = new URLSearchParams(location.search).get("tier");
    if (want && /^(pmc|maintainer|contributor)$/.test(want)) {
      filter.tier = want;
      [].forEach.call($("[data-lc-tiers]").children, function (x) { x.classList.toggle("active", x.dataset.tier === want); });
    }
    $("[data-lc-more]").addEventListener("click", function () { filter.all = true; apply(); });
    nav.addEventListener("click", function () { if (!filter.all) { filter.all = true; apply(); } });
    $("[data-lc-query]").addEventListener("input", function (e) { filter.q = e.target.value.trim().toLowerCase(); apply(); });
    $("[data-lc-tiers]").addEventListener("click", function (e) {
      var b = e.target.closest("button");
      if (!b) return;
      filter.tier = b.dataset.tier;
      [].forEach.call(this.children, function (x) { x.classList.toggle("active", x === b); });
      apply();
    });
    document.addEventListener("keydown", function (e) {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k" && !$("[data-lc-modal]").open) {
        e.preventDefault();
        e.stopPropagation();
        $("#find").scrollIntoView({ behavior: "smooth" });
        $("[data-lc-query]").focus();
      }
    }, true);
    apply();
  }
  function apply() {
    var shown = 0;
    var words = filter.q.split(/\s+/).filter(Boolean);
    var capped = !filter.all && !filter.q && !filter.tier;
    [].forEach.call($("[data-lc-list]").children, function (li) {
      var ok = (!filter.tier || li._card.tier === filter.tier) &&
        words.every(function (w) { return li._hay.indexOf(w) >= 0; });
      li.hidden = !ok || (capped && shown >= PAGE);
      if (ok) shown++;
    });
    var more = $("[data-lc-more]");
    more.hidden = !(capped && shown > PAGE);
    more.textContent = "Show all " + shown + " contributors";
    $("[data-lc-count]").textContent = shown === DATA.cards.length
      ? DATA.cards.length + (filter.sort === "no"
        ? " contributors, numbered in the order they first showed up."
        : " contributors, A to Z. No ranking.")
      : shown + " of " + DATA.cards.length;
    $("[data-lc-empty]").hidden = shown > 0;
    $("[data-lc-letters]").hidden = !!(filter.q || filter.tier || filter.sort === "no");
  }

  // ------------------------------------------------------------- card view
  var current = null;
  function open(card, fromLoad) {
    current = card;
    var modal = $("[data-lc-modal]");
    var flip = $("[data-lc-flip]");
    flip.classList.remove("is-flipped");
    // room for the arrows beside the card when there is a collectible card
    var width = Math.min(760, window.innerWidth - 48 - (card.collectible ? 120 : 0));
    $("[data-lc-stage]").style.width = width + "px";
    $("[data-lc-view]").classList.toggle("has-collectible", !!card.collectible);
    var img = $("[data-lc-collectible]");
    img.removeAttribute("src");
    if (card.collectible) {
      img.src = collectibleUrl(card);
      img.alt = card.name + "'s Lance PMC collectible card";
      img.style.height = width / 1.6 + "px";   // the card's height, so nothing below it moves
    }
    showCollectible(false);
    render($("[data-lc-front]"), card, "front", width);
    render($("[data-lc-back]"), card, "back", width);

    stats(card);
    var url = cardUrl(card);
    // the link sits inside the text, so X gets no separate url= to append
    $("[data-lc-share]").href = "https://x.com/intent/post?text=" + encodeURIComponent(shareText(card, url, "@lancedb"));
    $("[data-lc-save-card]").hidden = !card.collectible;
    // LinkedIn's share link takes only a URL (it attaches the card as the link
    // preview); the post itself is copied on click for the person to paste
    $("[data-lc-linkedin]").href = "https://www.linkedin.com/sharing/share-offsite/?url=" + encodeURIComponent(url);
    // their GitHub profile; without a known account, a jump to their changes below
    var link = $("[data-lc-changes-link]");
    link.hidden = !card.login && !card.commits;
    if (card.login) {
      link.href = "https://github.com/" + encodeURIComponent(card.login);
      link.target = "_blank";
      link.rel = "noopener";
      link.textContent = "@" + card.login + " on GitHub ↗";
    } else {
      link.href = "#changes";
      link.removeAttribute("target");
      link.textContent = "See " + (card.commits === 1 ? "their change" : "all " + card.commits + " changes") + " ↓";
    }
    $("[data-lc-changes-title]").textContent = card.commits > card.changes.length
      ? "Latest " + card.changes.length + " of " + card.commits + " changes"
      : !card.commits ? "No commits: they contribute outside the codebase"
      : (card.commits === 1 ? "Their change" : "All " + card.commits + " changes");
    var ol = $("[data-lc-changes]");
    ol.innerHTML = "";
    card.changes.forEach(function (c) {
      var li = el("li");
      li.appendChild(el("span", "lc-mono lc-dim", c.d));
      var a = el("a", null, c.s.replace(/\s*\(#\d+\)\s*$/, ""));
      var repo = (c.g && DATA.repos && DATA.repos[c.g]) || DATA.repo;
      a.href = c.pr ? repo + "/pull/" + c.pr : repo + "/commit/" + c.h;
      a.target = "_blank";
      a.rel = "noopener";
      li.appendChild(a);
      li.appendChild(el("span", "lc-mono lc-dim", c.g || c.r || "unreleased"));
      ol.appendChild(li);
    });
    var more = $("[data-lc-changes-more]");
    more.hidden = !card.login || !card.commits;
    if (card.login) {
      more.href = "https://github.com/search?type=commits&q=" + encodeURIComponent("org:lance-format author:" + card.login);
      more.textContent = "Everything by @" + card.login + " on GitHub ↗";
    }
    if (!fromLoad) setUrl(window.LC_ROSTER + encodeURIComponent(card.id) + "/");
    if (!modal.open) modal.showModal();
    modal.scrollTop = 0;
    document.title = card.name + " — Lance contributors";
  }
  // Counts, the contribution wall and the release bars under the card.
  function wallLevel(n) { return n >= 10 ? 4 : n >= 4 ? 3 : n >= 2 ? 2 : 1; }
  function stats(card) {
    var box = $("[data-lc-stats]");
    box.hidden = !card.commits;
    if (!card.commits) return;
    $('[data-lc-stat="commits"]').textContent = card.commits.toLocaleString();
    $('[data-lc-stat="releases"]').textContent = card.releases.length;
    $('[data-lc-stat="first"]').textContent = since(card);

    // the whole life of the project, the same for everyone, so walls compare
    function monthIdx(iso) { var d = iso.split("-"); return +d[0] * 12 + (+d[1] - 1); }
    var endIdx = monthIdx(DATA.generated), startIdx = monthIdx(DATA.cards.reduce(function (a, c) {
      return c.commits && c.first < a ? c.first : a;
    }, DATA.generated));
    var n = endIdx - startIdx + 1, months = card.months || {};
    var wall = $("[data-lc-wall]");
    wall.innerHTML = "";
    wall.style.gridTemplateColumns = "max-content repeat(" + n + ", minmax(6px, 1fr))";
    function ym(i) { return Math.floor(i / 12) + "-" + String(i % 12 + 1).padStart(2, "0"); }
    COLS.forEach(function (col) {
      var area = col[0];
      wall.appendChild(el("span", "lc-wall__label", AREA[area] ? AREA[area].label : area));
      for (var i = startIdx; i <= endIdx; i++) {
        var key = ym(i), count = (months[key] || {})[area] || 0;
        var cell = el("i");
        if (count) cell.dataset.l = wallLevel(count);
        cell.title = (AREA[area] ? AREA[area].label : area) + ", " + month(key + "-01") + ": " +
          count + (count === 1 ? " change" : " changes");
        wall.appendChild(cell);
      }
    });
    // a year label under each January, and under the first month
    wall.appendChild(el("span"));
    for (var j = startIdx; j <= endIdx; j++) {
      var label = el("span", "lc-wall__year", j === startIdx || j % 12 === 0 ? String(Math.floor(j / 12)) : "");
      wall.appendChild(label);
    }

    var lit = {};
    card.releases.forEach(function (i) { lit[i] = 1; });
    var bars = $("[data-lc-rel]");
    bars.innerHTML = "";
    DATA.releases.forEach(function (r, i) {
      var bar = el("i", lit[i] ? "on" : null);
      bar.title = r.tag + " · " + r.date + (lit[i] ? " · has their changes" : "");
      bars.appendChild(bar);
    });
    var rs = DATA.releases, axis = $("[data-lc-rel-axis]");
    axis.innerHTML = "";
    axis.appendChild(el("span", null, rs[0].tag + " · " + rs[0].date.slice(0, 7)));
    var mid = el("span");
    mid.appendChild(el("b", null, "In " + card.releases.length + " of " + rs.length));
    mid.appendChild(document.createTextNode(card.releases.length ? " · first " + rs[card.releases[0]].tag : ""));
    axis.appendChild(mid);
    axis.appendChild(el("span", null, rs[rs.length - 1].tag + " · " + rs[rs.length - 1].date.slice(0, 7)));
  }
  // Written for the person sharing their own card; they can edit it before posting.
  // Only X turns a pasted @handle into a real mention; on LinkedIn it stays text
  // until the person retypes it, which the note under the buttons asks for.
  function shareText(card, url, mention) {
    var no = "contributor No. " + pad(card.no);
    var who = card.tier === "pmc" ? ["I'm on the Lance PMC, and " + no, "#LancePMC"]
      : card.tier === "maintainer" ? ["I'm a Lance Maintainer, and " + no, "#LanceMaintainer"]
      : ["I'm Lance " + no, "#LanceContributor"];
    return who[0] + ". Check out my card!" + (url ? " " + url : "") + "\n\n" + mention + " " + who[1];
  }
  function collectibleUrl(card) {
    return (window.LC_ASSETS && window.LC_ASSETS[card.collectible]) ||
      new URL(card.collectible, new URL(window.LC_DATA, location.href)).href;
  }
  // PMC members: their contributor card, or the collectible card from their announcement
  function showCollectible(on) {
    $("[data-lc-stage]").hidden = on;
    $("[data-lc-collectible]").hidden = !on;
    $("[data-lc-prev]").hidden = !on;
    $("[data-lc-next]").hidden = on;
    $("[data-lc-hint]").textContent = on ? "Your PMC collectible card" : "Click the card to turn it over";
  }
  function close() {
    var modal = $("[data-lc-modal]");
    if (modal.open) modal.close();
  }
  function modalInit() {
    var modal = $("[data-lc-modal]");
    var stage = $("[data-lc-stage]");
    var flip = $("[data-lc-flip]");
    var baseTitle = document.title;
    modal.addEventListener("close", function () {
      current = null;
      document.title = baseTitle;
      if (cardInUrl()) setUrl();
    });
    modal.addEventListener("click", function (e) { if (e.target === modal) close(); });
    $("[data-lc-close]").addEventListener("click", close);
    stage.addEventListener("click", function () { flip.classList.toggle("is-flipped"); });
    stage.addEventListener("pointermove", function (e) {
      var r = stage.getBoundingClientRect();
      var x = (e.clientX - r.left) / r.width - 0.5, y = (e.clientY - r.top) / r.height - 0.5;
      stage.style.setProperty("--rx", (-y * 10).toFixed(2) + "deg");
      stage.style.setProperty("--ry", (x * 14).toFixed(2) + "deg");
      stage.style.setProperty("--lx", ((x + 0.5) * 100).toFixed(1) + "%");
      stage.style.setProperty("--ly", ((y + 0.5) * 100).toFixed(1) + "%");
    });
    stage.addEventListener("pointerleave", function () {
      stage.style.setProperty("--rx", "0deg");
      stage.style.setProperty("--ry", "0deg");
    });
    $("[data-lc-changes-link]").addEventListener("click", function (e) {
      if (current && current.login) return;   // their GitHub profile
      e.preventDefault();
      $("#changes").scrollIntoView({ behavior: "smooth" });
    });
    // the collectible card from their PMC announcement, as it was made
    $("[data-lc-save-card]").addEventListener("click", function () {
      if (!current || !current.collectible) return;
      var a = document.createElement("a");
      a.href = collectibleUrl(current);
      a.download = "lance-pmc-" + current.id + "-card.png";
      a.click();
    });
    // the front at 2400 x 1500 whatever the screen, as a PNG
    function cardPng(card) {
      var c = document.createElement("canvas");
      var dpr = window.devicePixelRatio;
      Object.defineProperty(window, "devicePixelRatio", { value: 2, configurable: true });
      return render(c, card, "front", 1200).then(function () {
        Object.defineProperty(window, "devicePixelRatio", { value: dpr, configurable: true });
        return new Promise(function (resolve, reject) {
          c.toBlob(function (blob) { blob ? resolve(blob) : reject(new Error("no image")); }, "image/png");
        });
      });
    }
    $("[data-lc-save]").addEventListener("click", function () {
      if (!current) return;
      var card = current;
      cardPng(card).then(function (blob) {
        var a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = "lance-contributor-" + pad(card.no) + "-" + card.id + ".png";
        a.click();
        setTimeout(function () { URL.revokeObjectURL(a.href); }, 2000);
      }).catch(function () { toast("Couldn't save the image in this browser"); });
    });
    $("[data-lc-copy]").addEventListener("click", function () {
      if (!current) return;
      try {
        // Safari wants the ClipboardItem made during the click, holding a promise
        navigator.clipboard.write([new ClipboardItem({ "image/png": cardPng(current) })])
          .then(function () { toast("Image copied"); },
                function () { toast("Couldn't copy the image in this browser"); });
      } catch (err) {
        toast("Couldn't copy the image in this browser");
      }
    });
    $("[data-lc-linkedin]").addEventListener("click", function () {
      if (!current || !navigator.clipboard) return;
      navigator.clipboard.writeText(shareText(current, "", "@LanceDB"))
        .then(function () { toast("Post copied. Paste it into LinkedIn"); }, function () {});
    });
    $("[data-lc-next]").addEventListener("click", function () { showCollectible(true); });
    $("[data-lc-prev]").addEventListener("click", function () { showCollectible(false); });
    // on the document: focus leaves the dialog when the clicked arrow hides
    document.addEventListener("keydown", function (e) {
      if (!modal.open || !current || !current.collectible) return;
      if (e.key === "ArrowRight") showCollectible(true);
      else if (e.key === "ArrowLeft") showCollectible(false);
    });
    window.addEventListener("popstate", function () {
      var id = cardInUrl();
      if (id && BY_ID[id]) open(BY_ID[id], true);
      else close();
    });
  }
  function toast(msg) {
    var t = el("div", "lc-toast", msg);
    ($("[data-lc-modal]").open ? $("[data-lc-modal]") : document.body).appendChild(t);
    setTimeout(function () { t.classList.add("is-out"); }, 1400);
    setTimeout(function () { t.remove(); }, 1900);
  }

  // ------------------------------------------------------------------ boot
  function summary() {
    var t = DATA.totals;
    var when = new Date(DATA.generated + "T00:00:00").toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" });
    var box = $("[data-lc-summary]");
    if (box) {
      box.textContent = t.contributors + " contributors and " + t.commits.toLocaleString() + " commits across " +
        (t.repos || 1) + " repositories, as of " + when + ".";
    }
  }

  function boot() {
    var fonts = document.fonts
      ? Promise.all([
          document.fonts.load('700 60px "Space Grotesk"'),
          document.fonts.load('600 60px "Space Grotesk"'),
          document.fonts.load('400 27px "IBM Plex Sans"'),
          document.fonts.load('500 25px "Roboto Mono"'),
          document.fonts.load('400 54px "Roboto Mono"'),
          document.fonts.load('600 60px "Roboto Mono"')
        ]).catch(function () {})
      : Promise.resolve();
    Promise.all([
      fetch(window.LC_DATA).then(function (r) {
        if (!r.ok) throw new Error(r.status);
        return r.json();
      }),
      loadImage(window.LC_LOGO, false),
      fonts
    ]).then(function (res) {
      DATA = res[0];
      logo = res[1];
      DATA.cards.forEach(function (c) { BY_ID[c.id] = c; });
      DATA.areas.forEach(function (a) { AREA[a.key] = a; });
      summary();
      directory();
      modalInit();
      var rnd = $("[data-lc-random]");
      if (rnd) rnd.addEventListener("click", function () {
        open(DATA.cards[Math.floor(Math.random() * DATA.cards.length)]);
      });
      var id = window.LC_CARD || cardInUrl();
      if (id && BY_ID[id]) {
        open(BY_ID[id], true);
        // an older ?c= link: show the card's own address instead
        if (!window.LC_CARD) setUrl(window.LC_ROSTER + encodeURIComponent(id) + "/", true);
      } else if (id) {   // on a roster, but no change in this repository yet
        var q = $("[data-lc-query]");
        q.value = id;
        filter.q = id.toLowerCase();
        apply();
        $("[data-lc-empty]").textContent = "@" + id + " doesn't have a card yet: cards are made from changes to Lance and its subprojects.";
        $("#roster") && $("#roster").scrollIntoView();
      }
    }).catch(function () {
      $("[data-lc-count]").textContent = "The contributor data isn't built yet. Run docs/scripts/contributor_cards.py.";
    });
  }

  window.LanceCards = { render: render, data: function () { return DATA; } };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();
