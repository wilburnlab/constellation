// A panel anchored under a toolbar button, opened and closed by it
// (Escape or a click outside closes it too).

import { attachDismiss } from '../../../engine/popover';

export class Anchored {
  readonly root: HTMLDivElement;
  private detach: (() => void) | null = null;

  constructor(
    readonly anchor: HTMLElement,
    className: string,
    private readonly onOpen?: () => void,
  ) {
    this.root = document.createElement('div');
    this.root.className = `xp-popover ${className}`;
    this.root.hidden = true;
    anchor.addEventListener('click', () => (this.isOpen ? this.close() : this.open()));
  }

  get isOpen(): boolean {
    return !this.root.hidden;
  }

  open(): void {
    if (this.isOpen) return;
    if (!this.root.isConnected) document.body.appendChild(this.root);
    const r = this.anchor.getBoundingClientRect();
    this.root.style.position = 'fixed';
    this.root.style.top = `${r.bottom + 4}px`;
    this.root.style.left = `${Math.max(4, r.left)}px`;
    this.root.style.zIndex = '30';
    this.root.hidden = false;
    this.onOpen?.();
    this.detach = attachDismiss(this.root, this.anchor, () => this.close());
  }

  close(): void {
    this.root.hidden = true;
    this.detach?.();
    this.detach = null;
  }

  dispose(): void {
    this.close();
    this.root.remove();
  }
}
