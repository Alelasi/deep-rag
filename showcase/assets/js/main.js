/* main.js - 总览页卡片悬停反馈与平滑锚点跳转
 * 注：深浅主题切换、导航滚动状态、阅读进度条与左侧 TOC ScrollSpy 均由 shell.js 统一接管
 */

document.addEventListener('DOMContentLoaded', () => {
  // 卡片悬停反馈（浅色模式仅描边微亮，深色模式叠加极弱指针光晕，均由 CSS 控制）
  const canHover = window.matchMedia('(hover: hover) and (pointer: fine)').matches;
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (canHover && !reduceMotion) {
    const hoverTargets = document.querySelectorAll(
      '.role-pane, .chart-card, .boundary-col, .compare-cell, .timeline-surface'
    );
    hoverTargets.forEach(card => {
      card.classList.add('has-spotlight');
      let rafId = null;
      let pending = null;

      card.addEventListener('pointermove', (e) => {
        if (document.documentElement.getAttribute('data-theme') !== 'dark') return;
        if (e.pointerType && e.pointerType !== 'mouse') return;
        const rect = card.getBoundingClientRect();
        if (!rect.width || !rect.height) return;
        pending = {
          x: `${(e.clientX - rect.left).toFixed(1)}px`,
          y: `${(e.clientY - rect.top).toFixed(1)}px`
        };
        if (!rafId) {
          rafId = requestAnimationFrame(() => {
            rafId = null;
            if (!pending) return;
            card.style.setProperty('--mx', pending.x);
            card.style.setProperty('--my', pending.y);
            card.classList.add('is-lit');
            pending = null;
          });
        }
      }, { passive: true });

      card.addEventListener('pointerleave', () => {
        pending = null;
        if (rafId) {
          cancelAnimationFrame(rafId);
          rafId = null;
        }
        card.classList.remove('is-lit');
      });
    });
  }

  // 平滑锚点跳转
  document.querySelectorAll('a[href^="#"]').forEach(anchor => {
    anchor.addEventListener('click', (e) => {
      const href = anchor.getAttribute('href');
      if (!href || href === '#' || href.length < 2) return;
      try {
        const target = document.querySelector(href);
        if (target) {
          e.preventDefault();
          target.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
      } catch (_err) {
        // 忽略非法选择器
      }
    });
  });
});
