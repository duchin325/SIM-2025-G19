# gui.py
# Interfaz gráfica con tkinter: selección de distribución y parámetros, generación,
# tabla paginada de la muestra, tabla de frecuencias y gráfico embebido.
from __future__ import annotations
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt

from logic import generate_sample, compute_histogram_table
from viz import create_hist_figure, frequency_table_to_text


PAGE_SIZE = 1000  # filas por página en la tabla de la muestra


class App(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Generador de Muestras y Histogramas")
        self.geometry("1150x750")

        style = ttk.Style(self)
        style.configure('Paned.TPanedwindow', sashthickness=8)
        # Estado
        self.sample: np.ndarray | None = None
        self.freq_rows = []
        self.current_page = 0

        # ----- Contenedores principales
        self._build_controls_frame()
        self._build_tables_frame()
        self._build_plot_frame()

    # ------------------- UI: Panel superior (controles) -------------------
    def _build_controls_frame(self) -> None:
        frm = ttk.LabelFrame(self, text="Parámetros de generación")
        frm.pack(fill="x", padx=8, pady=8)

        # Distribución
        ttk.Label(frm, text="Distribución:").grid(row=0, column=0, padx=5, pady=5, sticky="e")
        self.dist_var = tk.StringVar(value="Uniforme")
        self.cbo_dist = ttk.Combobox(frm, textvariable=self.dist_var, state="readonly",
                                     values=["Uniforme", "Exponencial", "Normal"], width=15)
        self.cbo_dist.grid(row=0, column=1, padx=5, pady=5, sticky="w")
        self.cbo_dist.bind("<<ComboboxSelected>>", lambda e: self._refresh_params_ui())

        # Tamaño muestra
        ttk.Label(frm, text="Tamaño de la muestra (1..1,000,000):").grid(row=0, column=2, padx=5, pady=5, sticky="e")
        self.n_var = tk.StringVar(value="1000")
        self.ent_n = ttk.Entry(frm, textvariable=self.n_var, width=15)
        self.ent_n.grid(row=0, column=3, padx=5, pady=5, sticky="w")

        # Bins
        ttk.Label(frm, text="Intervalos (bins):").grid(row=0, column=4, padx=5, pady=5, sticky="e")
        self.bins_var = tk.IntVar(value=10)
        self.cbo_bins = ttk.Combobox(frm, textvariable=self.bins_var, state="readonly",
                                     values=[5, 10, 15, 20, 25], width=8)
        self.cbo_bins.grid(row=0, column=5, padx=5, pady=5, sticky="w")

        # Marco de parámetros específicos
        self.params_frame = ttk.Frame(frm)
        self.params_frame.grid(row=1, column=0, columnspan=6, padx=5, pady=(5, 0), sticky="w")
        self._build_params_controls()  # crea inputs para la distribución actual

        # Botones
        btns = ttk.Frame(frm)
        btns.grid(row=2, column=0, columnspan=6, sticky="w", padx=5, pady=8)

        self.btn_generate = ttk.Button(btns, text="Generar", command=self._on_generate)
        self.btn_generate.grid(row=0, column=0, padx=4)

        self.btn_plot = ttk.Button(btns, text="Graficar", command=self._on_plot, state="disabled")
        self.btn_plot.grid(row=0, column=1, padx=4)

    def _build_params_controls(self) -> None:
        # Limpia y vuelve a crear inputs según la distribución
        for w in self.params_frame.winfo_children():
            w.destroy()

        dist = self.dist_var.get().strip().lower()
        if dist == "uniforme":
            ttk.Label(self.params_frame, text="a:").grid(row=0, column=0, padx=5, pady=5, sticky="e")
            self.a_var = tk.StringVar(value="0")
            ttk.Entry(self.params_frame, textvariable=self.a_var, width=12).grid(row=0, column=1, padx=5, pady=5, sticky="w")

            ttk.Label(self.params_frame, text="b:").grid(row=0, column=2, padx=5, pady=5, sticky="e")
            self.b_var = tk.StringVar(value="1")
            ttk.Entry(self.params_frame, textvariable=self.b_var, width=12).grid(row=0, column=3, padx=5, pady=5, sticky="w")

        elif dist == "exponencial":
            ttk.Label(self.params_frame, text="λ (lambda):").grid(row=0, column=0, padx=5, pady=5, sticky="e")
            self.lam_var = tk.StringVar(value="1")
            ttk.Entry(self.params_frame, textvariable=self.lam_var, width=12).grid(row=0, column=1, padx=5, pady=5, sticky="w")

        elif dist == "normal":
            ttk.Label(self.params_frame, text="μ (media):").grid(row=0, column=0, padx=5, pady=5, sticky="e")
            self.mu_var = tk.StringVar(value="0")
            ttk.Entry(self.params_frame, textvariable=self.mu_var, width=12).grid(row=0, column=1, padx=5, pady=5, sticky="w")

            ttk.Label(self.params_frame, text="σ (desvío):").grid(row=0, column=2, padx=5, pady=5, sticky="e")
            self.sigma_var = tk.StringVar(value="1")
            ttk.Entry(self.params_frame, textvariable=self.sigma_var, width=12).grid(row=0, column=3, padx=5, pady=5, sticky="w")

    def _refresh_params_ui(self) -> None:
        self._build_params_controls()

    # ------------------- UI: Panel medio (tablas) -------------------
    def _build_tables_frame(self) -> None:
        # frm = ttk.Panedwindow(self, orient="horizontal")
        # frm.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        frm = ttk.Panedwindow(self, orient="horizontal", style='Paned.TPanedwindow')
        frm.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        # Tabla de muestra (con paginación)
        left = ttk.Labelframe(frm, text="Muestra generada (redondeada a 4 decimales)")
        frm.add(left, weight=2)

        self.tree = ttk.Treeview(left, columns=("idx", "valor"), show="headings", height=16)
        self.tree.heading("idx", text="#")
        self.tree.heading("valor", text="Valor")
        self.tree.column("idx", width=70, anchor="e")
        self.tree.column("valor", width=150, anchor="e")
        self.tree.pack(fill="both", expand=True, padx=6, pady=6)

        pager = ttk.Frame(left)
        pager.pack(fill="x", padx=6, pady=(0, 6))
        self.btn_prev = ttk.Button(pager, text="◀ Anterior", command=self._prev_page, state="disabled")
        self.btn_prev.pack(side="left")
        self.lbl_page = ttk.Label(pager, text="Página 0/0")
        self.lbl_page.pack(side="left", padx=8)
        self.btn_next = ttk.Button(pager, text="Siguiente ▶", command=self._next_page, state="disabled")
        self.btn_next.pack(side="left")

        # Tabla de frecuencias (texto)
        right = ttk.Labelframe(frm, text="Tabla de frecuencias (histograma textual)")
        frm.add(right, weight=3)

        self.txt_freq = tk.Text(right, height=18, wrap="none", font=("Consolas", 10))
        self.txt_freq.pack(fill="both", expand=True, padx=6, pady=6)

        # Scroll horizontal/vertical para el texto
        xscroll = ttk.Scrollbar(right, orient="horizontal", command=self.txt_freq.xview)
        xscroll.pack(fill="x", padx=6, pady=(0, 6))
        self.txt_freq.configure(xscrollcommand=xscroll.set)

    # ------------------- UI: Panel inferior (gráfico) -------------------
    # def _build_plot_frame(self) -> None:
    #     frm = ttk.LabelFrame(self, text="Histograma (matplotlib)")
    #     frm.pack(fill="both", expand=True, padx=8, pady=(0, 8))
    #     self.plot_container = frm
    #     self.canvas = None  # FigureCanvasTkAgg
    def _build_plot_frame(self) -> None:
        frm = ttk.LabelFrame(self, text="Histograma (matplotlib)")
        frm.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.plot_container = frm
        self.canvas = None  # FigureCanvasTkAgg

    # Para ajustar tamaño del gráfico según el contenedor
        self._target_dpi = 100
        self.plot_container.bind("<Configure>", self._on_plot_container_resize)


    # ------------------- Acciones -------------------
    def _on_generate(self) -> None:
        try:
            dist = self.dist_var.get().strip().lower()
            n = int(self.n_var.get())
            bins = int(self.bins_var.get())

            # Leer parámetros según la distribución
            params = {}
            if dist == "uniforme":
                a = float(self.a_var.get())
                b = float(self.b_var.get())
                params = {"a": a, "b": b}
            elif dist == "exponencial":
                lam = float(self.lam_var.get())
                params = {"lam": lam}
            elif dist == "normal":
                mu = float(self.mu_var.get())
                sigma = float(self.sigma_var.get())
                params = {"mu": mu, "sigma": sigma}

            # Generar
            self.sample = generate_sample(dist, params, n)
            _, _, rows = compute_histogram_table(self.sample, bins)
            self.freq_rows = rows

            # Refrescar UI
            self.current_page = 0
            self._refresh_sample_table()
            self._refresh_freq_text()

            # Habilitar botón Graficar
            self.btn_plot.configure(state="normal")

            messagebox.showinfo("OK", f"Muestra generada correctamente (n={n}).")

        except ValueError as e:
            messagebox.showerror("Error de validación", str(e))
        except Exception as e:
            messagebox.showerror("Error", f"Ocurrió un error: {e}")

    # def _on_plot(self) -> None:
    #     if self.sample is None or len(self.sample) == 0:
    #         messagebox.showwarning("Atención", "Primero debe generar la muestra.")
    #         return
    #     bins = int(self.bins_var.get())

    #     fig = create_hist_figure(self.sample, bins)

    #     # Embebido en Tk
    #     if self.canvas is not None:
    #         self.canvas.get_tk_widget().destroy()
    #     self.canvas = FigureCanvasTkAgg(fig, master=self.plot_container)
    #     self.canvas.draw()
    #     self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=6, pady=6)

    def _on_plot(self) -> None:
        """Dibuja el histograma, adaptando tamaño al contenedor."""
        if self.sample is None or len(self.sample) == 0:
            messagebox.showwarning("Atención", "Primero debe generar la muestra.")
            return

        bins = int(self.bins_var.get())

    # Tamaño inicial según el contenedor disponible
        cont_w = max(400, self.plot_container.winfo_width() - 16)
        cont_h = max(300, self.plot_container.winfo_height() - 60)
        width_in = cont_w / self._target_dpi
        height_in = cont_h / self._target_dpi

    # Crear Figure del tamaño adecuado
        fig = plt.Figure(figsize=(width_in, height_in), dpi=self._target_dpi)
        ax = fig.add_subplot(111)

    # Histograma (idéntico a create_hist_figure, pero sobre 'ax' local)
        counts, edges = np.histogram(self.sample, bins=bins)
        widths = edges[1:] - edges[:-1]
        ax.bar(edges[:-1], counts, width=widths, align="edge", edgecolor="black")

        ax.set_xlabel("Valor (límites de intervalo)")
        ax.set_ylabel("Frecuencia")
        ax.set_title(f"Histograma (n={len(self.sample)}, bins={bins})")

        ax.set_xticks(edges)
        ax.tick_params(axis="x", labelrotation=45)

        for left, width, c in zip(edges[:-1], widths, counts):
            if c > 0:
                ax.text(left + width / 2, c, str(int(c)),
                    ha="center", va="bottom", fontsize=8)

        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()

    # (Re)embebido en Tk
        if self.canvas is not None:
            self.canvas.get_tk_widget().destroy()
            self.canvas = None

        self.canvas = FigureCanvasTkAgg(fig, master=self.plot_container)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=6, pady=6)




    def _on_plot_container_resize(self, event: tk.Event) -> None:
        """Ajusta el tamaño del gráfico al tamaño actual del contenedor."""
        if self.canvas is None:
            return
        fig = self.canvas.figure
        if fig is None:
            return

    # espacio interno para márgenes/toolbars
        width_px = max(200, event.width - 16)
        height_px = max(200, event.height - 60)

        fig.set_size_inches(width_px / self._target_dpi,
                        height_px / self._target_dpi,
                        forward=True)
        self.canvas.draw_idle()


    # ------------------- Helpers UI -------------------
    def _refresh_sample_table(self) -> None:
        # Vaciar
        for row in self.tree.get_children():
            self.tree.delete(row)

        if self.sample is None:
            self.lbl_page.configure(text="Página 0/0")
            self.btn_prev.configure(state="disabled")
            self.btn_next.configure(state="disabled")
            return

        total = len(self.sample)
        total_pages = max(1, (total + PAGE_SIZE - 1) // PAGE_SIZE)

        # Limitar current_page
        self.current_page = max(0, min(self.current_page, total_pages - 1))
        start = self.current_page * PAGE_SIZE
        end = min(start + PAGE_SIZE, total)

        # Insertar filas
        for i in range(start, end):
            self.tree.insert("", "end", values=(i + 1, f"{self.sample[i]:.4f}"))

        # Pager
        self.lbl_page.configure(text=f"Página {self.current_page + 1}/{total_pages}")
        self.btn_prev.configure(state="normal" if self.current_page > 0 else "disabled")
        self.btn_next.configure(state="normal" if self.current_page < total_pages - 1 else "disabled")

    def _refresh_freq_text(self) -> None:
        self.txt_freq.delete("1.0", "end")
        if not self.freq_rows:
            return
        text = frequency_table_to_text(self.freq_rows)
        self.txt_freq.insert("1.0", text)

    def _prev_page(self) -> None:
        self.current_page -= 1
        self._refresh_sample_table()

    def _next_page(self) -> None:
        self.current_page += 1
        self._refresh_sample_table()


def main() -> None:
    app = App()
    app.mainloop()
