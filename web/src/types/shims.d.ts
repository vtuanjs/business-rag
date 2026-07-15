// katex/contrib/auto-render ships no type declarations of its own.
declare module "katex/contrib/auto-render" {
  interface AutoRenderDelimiter {
    left: string;
    right: string;
    display: boolean;
  }

  interface AutoRenderOptions {
    delimiters?: AutoRenderDelimiter[];
    throwOnError?: boolean;
  }

  export default function renderMathInElement(el: HTMLElement, options?: AutoRenderOptions): void;
}
