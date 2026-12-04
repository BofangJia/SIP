




(function () {
  'use strict';
  var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  function load(v) { if (!v.getAttribute('src') && v.dataset.src) v.src = v.dataset.src; }
  function play(v) { load(v); var p = v.play(); if (p && p.catch) p.catch(function () {}); }

   
  var results = document.getElementById('results');
  var tabs = Array.prototype.slice.call(document.querySelectorAll('.tabs .tab'));
  var select = function (tab) {
    tabs.forEach(function (t) {
      var on = t === tab;
      t.setAttribute('aria-selected', on ? 'true' : 'false');
      t.tabIndex = on ? 0 : -1;
      document.getElementById(t.getAttribute('aria-controls')).hidden = !on;
    });
    var top = results.getBoundingClientRect().top;   
    if (top < 0) window.scrollTo({ top: top + window.pageYOffset, behavior: 'instant' });
  };
  tabs.forEach(function (t, i) {
    t.addEventListener('click', function () { select(t); });
    t.addEventListener('keydown', function (e) {   
      var d = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0;
      if (!d) return;
      var next = tabs[(i + d + tabs.length) % tabs.length];
      select(next);
      next.focus();
    });
  });

   
   
   
   
  var DATA = window.SIP_ROLLOUTS, gallery = document.getElementById('gallery'), player = document.getElementById('player');
  var CONDITIONS = [   
    ['standard', 'Standard', '', 'The standard setting, in which SIP collects its 20 post-training rollouts per task.'],
    ['objects', 'Object Perturbations', ' with Unseen Objects', 'Object perturbations replace the task objects with unseen ' +
      'objects of a different color or shape and add unseen objects that are not part of the task.'],
    ['lighting', 'Dynamic Colored Lighting', ' under Changing Colored Light', 'Dynamic colored lighting illuminates the ' +
      'scene with a colored light that changes during the rollout.'],
    ['placements', 'Out-of-Distribution Placements', ' from Unseen Placements', 'Out-of-distribution placements put the ' +
      'objects at positions outside the range of the demonstrations.']
  ];
  var ICON = {
    play: '<svg viewBox="0 0 12 12" aria-hidden="true"><path d="M2.5 1.2v9.6L10.6 6z" fill="currentColor"/></svg>',
    success: '<svg viewBox="0 0 12 12" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2.5 6.3 5 8.7l4.6-5"/></svg>',
    failure: '<svg viewBox="0 0 12 12" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="M3.2 3.2l5.6 5.6M8.8 3.2l-5.6 5.6"/></svg>'
  };
  var VIDEOS = './static/videos/rollouts/', CARDS = './static/images/rollouts/';
  var hoverable = !reduce && window.matchMedia && window.matchMedia('(hover: hover) and (pointer: fine)').matches;

  if (DATA && gallery && player) {
    var items = [];
    CONDITIONS.forEach(function (c) {
      DATA[c[0]].forEach(function (t) {
        items.push({ stem: c[0] + '_' + t.slug, cond: c[0], condName: c[1], note: c[3], title: t.task + c[2], base: t.base, sip: t.sip });
      });
    });
    gallery.innerHTML = items.map(function (it, i) {
      return '<button class="tile" type="button" data-i="' + i + '" data-cond="' + it.cond + '" aria-label="Play ' + it.title +
        ', Long-WAM ' + it.base.rate + '% and Long-WAM + SIP ' + it.sip.rate + '% success">' +
        '<img class="tile-img" src="' + CARDS + it.stem + '.jpg" alt="" width="1280" height="720" loading="lazy">' +
        (hoverable ? '<video class="tile-video" muted loop playsinline preload="none" data-src="' + VIDEOS + it.stem + '_sip.mp4"></video>' : '') +
        '<span class="tile-shade"></span><span class="tile-mark">SIP</span>' +
        '<span class="tile-rate">' + it.base.rate + '% &rarr; ' + it.sip.rate + '%</span>' +
        '<span class="tile-play">' + ICON.play + 'Play Video</span>' +
        '<span class="tile-title">' + it.title + '</span><span class="tile-bar"><i></i></span></button>';
    }).join('');
    var tiles = Array.prototype.slice.call(gallery.querySelectorAll('.tile'));

     
    var chips = Array.prototype.slice.call(document.querySelectorAll('#rollouts .filters button'));
    var showCondition = function (cond) {
      chips.forEach(function (x) {
        var on = x.dataset.filter === cond;
        x.classList.toggle('is-active', on);
        x.setAttribute('aria-pressed', on ? 'true' : 'false');
      });
      tiles.forEach(function (t) { t.hidden = t.dataset.cond !== cond; });
    };
    chips.forEach(function (b) { b.addEventListener('click', function () { showCondition(b.dataset.filter); }); });
    showCondition('standard');

     
    if (hoverable) tiles.forEach(function (tile) {
      var v = tile.querySelector('.tile-video'), bar = tile.querySelector('.tile-bar i'), raf = 0;
      var tick = function () {
        if (v.duration) bar.style.width = (100 * v.currentTime / v.duration) + '%';
        raf = requestAnimationFrame(tick);
      };
      v.addEventListener('playing', function () { if (tile.matches(':hover')) tile.classList.add('is-previewing'); });
      tile.addEventListener('mouseenter', function () { load(v); v.currentTime = 0; play(v); cancelAnimationFrame(raf); tick(); });
      tile.addEventListener('mouseleave', function () {
        v.pause(); tile.classList.remove('is-previewing'); cancelAnimationFrame(raf); bar.style.width = '0';
      });
    });

     
    var pairEl = document.getElementById('player-pair'), current = 0, sync = 0;
    var clip = function (it, m, label) {
      var c = it[m], src = VIDEOS + it.stem + '_' + m;
      return '<figure class="pv' + (m === 'sip' ? ' is-sip' : '') + '"><div class="pv-frame" data-end="' + c.end + '">' +
        '<video muted loop playsinline preload="auto" poster="' + src + '.jpg" src="' + src + '.mp4" aria-label="' + label + '"></video>' +
        '<span class="outcome ' + c.outcome + '">' + ICON[c.outcome] + (c.outcome === 'success' ? 'Success' : 'Failure') + '</span></div>' +
        '<figcaption><b>' + label + '</b><span>' + c.rate + '% success over 20 trials</span></figcaption></figure>';
    };
    var stop = function () {
      clearInterval(sync);
      pairEl.querySelectorAll('video').forEach(function (v) { v.pause(); v.removeAttribute('src'); v.load(); });
      pairEl.innerHTML = '';
    };
    var show = function (i) {
      var it = items[i];
      stop();
      current = i;
      document.getElementById('player-cond').textContent = it.condName;
      document.getElementById('player-title').textContent = it.title;
      document.getElementById('player-note').textContent = it.note + ' Both rollouts play together at 4× speed. Click a video to pause.';
      pairEl.innerHTML = clip(it, 'base', 'Long-WAM') + clip(it, 'sip', 'Long-WAM + SIP');
      var vids = Array.prototype.slice.call(pairEl.querySelectorAll('video'));
      vids.forEach(function (v) {
        var frame = v.parentNode, end = parseFloat(frame.dataset.end);
        v.addEventListener('timeupdate', function () { frame.classList.toggle('is-ended', v.currentTime >= end - 0.05); });
        v.addEventListener('click', function () {
          var resume = vids[1].paused;
          vids.forEach(function (x) { if (resume) play(x); else x.pause(); });
        });
        play(v);
      });
      sync = setInterval(function () {   
        var t = vids[1].currentTime;
        if (!vids[1].paused && Math.abs(vids[0].currentTime - t) > 0.2 && !vids[0].seeking) vids[0].currentTime = t;
      }, 1000);
    };
    var open = function (i) {
      player.hidden = false;
      document.body.style.overflow = 'hidden';
      show(i);
      player.querySelector('.close').focus();
    };
    var close = function () {   
      if (player.hidden) return;
      stop();
      player.hidden = true;
      document.body.style.overflow = '';
      showCondition(items[current].cond);
      tiles[current].focus();
    };
    var step = function (d) { show((current + d + items.length) % items.length); };   
    tiles.forEach(function (t) { t.addEventListener('click', function () { open(+t.dataset.i); }); });
    player.addEventListener('click', function (e) {
      if (e.target === player) { close(); return; }
      var b = e.target.closest('.nav-btn');
      if (!b) return;
      if (b.classList.contains('close')) close(); else step(+b.dataset.step);
    });
    document.addEventListener('keydown', function (e) {
      if (player.hidden) return;
      if (e.key === 'Escape') close();
      else if (e.key === 'ArrowRight') step(1);
      else if (e.key === 'ArrowLeft') step(-1);
    });
  }

   
  var copy = document.querySelector('.citation .copy');
  if (copy) {
    copy.addEventListener('click', function () {
      var text = document.querySelector('.citation pre').innerText;
      var done = function (ok) {
        copy.textContent = ok ? 'Copied' : 'Select and copy';
        setTimeout(function () { copy.textContent = 'Copy BibTeX'; }, 1400);
      };
      if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(text).then(function () { done(true); }, function () { done(false); });
      else done(false);
    });
  }

  // Live upvote count from the Hugging Face paper page, shown once the paper has votes
  var hfPaper = document.querySelector('.btn.hf-paper')
  if (hfPaper) fetch('https://huggingface.co/api/papers/2612.06153')
    .then(function (r) { return r.ok ? r.json() : null })
    .then(function (d) {
      if (!d || !(d.upvotes > 0)) return
      var n = hfPaper.querySelector('.upvotes')
      n.textContent = '\u25B2 ' + d.upvotes
      n.hidden = false
    })
    .catch(function () {})
})();
