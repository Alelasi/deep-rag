/* main.js - 导航栏状态与平滑锚点滚动（克制零干扰交互） */

document.addEventListener('DOMContentLoaded', () => {
  const navbar = document.getElementById('navbar') || document.querySelector('.navbar');
  if (navbar) {
    const syncNav = () => {
      navbar.classList.toggle('scrolled', window.scrollY > 24);
    };
    window.addEventListener('scroll', syncNav, { passive: true });
    syncNav();
  }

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
