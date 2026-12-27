/* shell.js - 全站共享导航壳层 + 深浅主题同步 + 左侧目录 ScrollSpy + 阅读进度条
 * 零依赖经典脚本（禁用 ES Module，确保 HTTP(S) 与双击 file:// 均可正常运行）
 */
(function () {
  'use strict';

  var THEME_KEY = 'deeprag-theme';

  function getSavedTheme() {
    try {
      var saved = localStorage.getItem(THEME_KEY);
      if (saved === 'dark' || saved === 'light') return saved;
    } catch (_e) {}
    return 'light';
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute('data-theme', theme);
    try {
      localStorage.setItem(THEME_KEY, theme);
    } catch (_e) {}

    var btns = document.querySelectorAll('.site-theme-btn, #theme-toggle');
    btns.forEach(function (btn) {
      var label = btn.querySelector('.theme-label');
      if (label) {
        label.textContent = theme === 'dark' ? '浅色' : '深色';
      }
      btn.setAttribute('aria-label', theme === 'dark' ? '切换浅色主题' : '切换深色主题');
      btn.setAttribute('title', theme === 'dark' ? '切换浅色主题' : '切换深色主题');
    });

    try {
      window.dispatchEvent(new CustomEvent('deeprag:themechange', { detail: { theme: theme } }));
    } catch (_e) {}
  }

  // 页面加载早期同步主题，避免闪烁
  if (!document.documentElement.getAttribute('data-theme')) {
    document.documentElement.setAttribute('data-theme', getSavedTheme());
  }

  function joinPath(root, rel) {
    if (!root || root === '.') return rel;
    return root.replace(/\/+$/, '') + '/' + rel;
  }

  function buildTopbar(mount) {
    var active = mount.getAttribute('data-active') || 'home';
    var root = mount.getAttribute('data-root') || '.';
    var showProgress = mount.getAttribute('data-progress') !== 'false';
    var brandSub = mount.getAttribute('data-brand-sub') || 'v2.9.x';

    var pages = [
      { id: 'home', label: '总览', href: joinPath(root, 'index.html') },
      { id: 'pm', label: '可靠性实验台', href: joinPath(root, 'pm/index.html') },
      { id: 'prd', label: 'PRD 工作台', href: joinPath(root, 'pm/prd-studio/index.html') },
      { id: 'eval', label: '评测契约台', href: joinPath(root, 'pm/eval-spec-studio/index.html') }
    ];

    var logoSvg =
      '<svg viewBox="0 0 48 48" width="18" height="18" fill="none" stroke="currentColor" stroke-width="3.2" stroke-linecap="round" aria-hidden="true">' +
      '<circle cx="10" cy="12" r="4.5"></circle>' +
      '<circle cx="38" cy="12" r="4.5"></circle>' +
      '<circle cx="24" cy="38" r="4.5"></circle>' +
      '<path d="M13.5 15.5 20.5 34M34.5 15.5 27.5 34M15 12h18"></path>' +
      '</svg>';

    var sunSvg =
      '<svg class="icon-sun" viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
      '<circle cx="12" cy="12" r="4"></circle>' +
      '<path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"></path>' +
      '</svg>';

    var moonSvg =
      '<svg class="icon-moon" viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
      '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path>' +
      '</svg>';

    var menuSvg =
      '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true">' +
      '<path d="M4 7h16M4 12h16M4 17h16"></path>' +
      '</svg>';

    var ghSvg =
      '<svg viewBox="0 0 24 24" width="14" height="14" fill="currentColor" aria-hidden="true">' +
      '<path d="M12 0C5.37 0 0 5.37 0 12c0 5.31 3.435 9.795 8.205 11.385.6.105.825-.255.825-.57 0-.285-.015-1.23-.015-2.235-3.015.555-3.795-.735-4.035-1.41-.135-.345-.72-1.41-1.23-1.695-.42-.225-1.02-.78-.015-.795.945-.015 1.62.87 1.845 1.23 1.08 1.815 2.805 1.305 3.495.99.105-.78.42-1.305.765-1.605-2.67-.3-5.46-1.335-5.46-5.925 0-1.305.465-2.385 1.23-3.225-.12-.3-.54-1.53.12-3.18 0 0 1.005-.315 3.3 1.23.96-.27 1.98-.405 3-.405s2.04.135 3 .405c2.295-1.56 3.3-1.23 3.3-1.23.66 1.65.24 2.88.12 3.18.765.84 1.23 1.905 1.23 3.225 0 4.605-2.805 5.625-5.475 5.925.435.375.81 1.095.81 2.22 0 1.605-.015 2.895-.015 3.3 0 .315.225.69.825.57A12.02 12.02 0 0024 12c0-6.63-5.37-12-12-12z"/>' +
      '</svg>';

    var tabsHtml = pages.map(function (p) {
      var cls = 'site-page-tab' + (p.id === active ? ' is-active' : '');
      var aria = p.id === active ? ' aria-current="page"' : '';
      return '<a class="' + cls + '" href="' + p.href + '"' + aria + '>' + p.label + '</a>';
    }).join('');

    var nav = document.createElement('nav');
    nav.className = 'site-navbar';
    nav.id = 'navbar';
    nav.setAttribute('aria-label', '主导航');
    nav.innerHTML =
      '<div class="site-nav-inner">' +
        '<a class="site-brand" href="' + joinPath(root, 'index.html') + '">' +
          logoSvg +
          '<span>DeepRAG</span>' +
          '<span class="site-brand-sub">' + brandSub + '</span>' +
        '</a>' +
        '<div class="site-page-tabs" role="navigation" aria-label="页面切换">' + tabsHtml + '</div>' +
        '<div class="site-nav-actions">' +
          '<button type="button" class="site-theme-btn" id="theme-toggle" aria-label="切换深浅主题">' +
            sunSvg + moonSvg + '<span class="theme-label">深色</span>' +
          '</button>' +
          '<a class="site-gh-btn" href="https://github.com/Alelasi/deep-rag" target="_blank" rel="noopener">' +
            ghSvg + '<span>GitHub</span>' +
          '</a>' +
          '<button type="button" class="site-mobile-toggle" id="site-mobile-toggle" aria-expanded="false" aria-controls="site-mobile-drawer" aria-label="打开菜单">' +
            menuSvg +
          '</button>' +
        '</div>' +
      '</div>' +
      (showProgress ? '<div class="site-scroll-progress" id="scroll-progress" aria-hidden="true"></div>' : '');

    // 构建移动抽屉（含页面切换 + 可选页内目录）
    var drawer = document.createElement('div');
    drawer.className = 'site-mobile-drawer';
    drawer.id = 'site-mobile-drawer';
    var drawerPages = pages.map(function (p) {
      var cls = p.id === active ? 'is-active' : '';
      return '<a class="' + cls + '" href="' + p.href + '"><span>' + p.label + '</span>' + (p.id === active ? '<small>当前</small>' : '') + '</a>';
    }).join('');

    drawer.innerHTML = drawerPages +
      '<div class="site-mobile-divider"></div>' +
      '<a href="https://github.com/Alelasi/deep-rag" target="_blank" rel="noopener"><span>GitHub 仓库</span><small>↗</small></a>';

    // 收集页内 TOC 锚点并注入移动抽屉
    var tocLinks = document.querySelectorAll('.doc-toc-list a[href^="#"]');
    if (tocLinks.length > 0) {
      var tocBlock = document.createElement('div');
      var label = document.createElement('div');
      label.className = 'site-mobile-toc-label';
      label.textContent = '本页目录';
      tocBlock.appendChild(label);
      tocLinks.forEach(function (a) {
        var clone = document.createElement('a');
        clone.href = a.getAttribute('href');
        clone.textContent = a.textContent;
        tocBlock.appendChild(clone);
      });
      var divider = document.createElement('div');
      divider.className = 'site-mobile-divider';
      drawer.appendChild(divider);
      drawer.appendChild(tocBlock);
    }

    mount.replaceWith(nav);
    nav.insertAdjacentElement('afterend', drawer);

    var toggle = document.getElementById('site-mobile-toggle');
    if (toggle) {
      toggle.addEventListener('click', function () {
        var open = drawer.classList.toggle('is-open');
        toggle.setAttribute('aria-expanded', String(open));
      });
      drawer.querySelectorAll('a').forEach(function (a) {
        a.addEventListener('click', function () {
          drawer.classList.remove('is-open');
          toggle.setAttribute('aria-expanded', 'false');
        });
      });
    }

    var themeBtn = nav.querySelector('#theme-toggle');
    if (themeBtn) {
      themeBtn.addEventListener('click', function () {
        var cur = document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'light';
        applyTheme(cur === 'dark' ? 'light' : 'dark');
      });
    }

    applyTheme(getSavedTheme());
  }

  function initScrollAndSpy() {
    var nav = document.querySelector('.site-navbar');
    var bar = document.getElementById('scroll-progress');
    var raf = null;

    function flush() {
      raf = null;
      var y = window.scrollY || document.documentElement.scrollTop || 0;
      if (nav) nav.classList.toggle('scrolled', y > 24);
      if (bar) {
        var max = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
        var ratio = Math.min(1, Math.max(0, y / max));
        bar.style.transform = 'scaleX(' + ratio.toFixed(4) + ')';
      }
    }

    window.addEventListener('scroll', function () {
      if (!raf) raf = requestAnimationFrame(flush);
    }, { passive: true });
    window.addEventListener('resize', function () {
      if (!raf) raf = requestAnimationFrame(flush);
    }, { passive: true });
    flush();

    // 左侧 TOC ScrollSpy（IntersectionObserver）
    var tocLinks = Array.prototype.slice.call(document.querySelectorAll('.doc-toc-list a[href^="#"]'));
    if (!tocLinks.length) return;

    var linkMap = {};
    var targets = [];
    tocLinks.forEach(function (a) {
      var id = (a.getAttribute('href') || '').slice(1);
      if (!id) return;
      var el = document.getElementById(id);
      if (el) {
        linkMap[id] = a;
        targets.push(el);
      }
    });

    if (!targets.length) return;

    function setActive(id) {
      tocLinks.forEach(function (a) {
        a.classList.toggle('is-active', a === linkMap[id]);
      });
    }

    // 初始高亮第一个
    setActive(targets[0].id);

    if ('IntersectionObserver' in window) {
      var visible = {};
      var observer = new IntersectionObserver(function (entries) {
        entries.forEach(function (entry) {
          visible[entry.target.id] = entry.isIntersecting;
        });
        for (var i = 0; i < targets.length; i++) {
          if (visible[targets[i].id]) {
            setActive(targets[i].id);
            return;
          }
        }
      }, {
        rootMargin: '-18% 0px -65% 0px',
        threshold: [0, 0.25]
      });
      targets.forEach(function (el) { observer.observe(el); });
    }
  }

  function boot() {
    var mount = document.getElementById('site-shell-nav');
    if (mount) {
      buildTopbar(mount);
    } else {
      applyTheme(getSavedTheme());
    }
    initScrollAndSpy();
  }

  // 暴露最小全局接口供页面按需读取或切换主题
  window.DEEPRAG_SHELL = {
    getTheme: getSavedTheme,
    setTheme: applyTheme
  };

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }
})();
