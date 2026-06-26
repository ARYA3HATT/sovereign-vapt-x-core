import time
import psutil

class ResourceMonitor:
    def __init__(self):
        self.start_time = None
        self.max_ram = 0

    def _get_ollama_ram_mb(self):
        total_ram = 0
        try:
            for p in psutil.process_iter(['name']):
                name = p.info['name']
                if name and ('ollama' in name.lower() or 'llama' in name.lower()):
                    total_ram += p.memory_info().rss
        except:
            pass
        return total_ram / (1024 * 1024)

    def __enter__(self):
        self.start_time = time.time()
        self.max_ram = self._get_ollama_ram_mb()
        return self

    def record_chunk(self):
        current_ram = self._get_ollama_ram_mb()
        if current_ram > self.max_ram:
            self.max_ram = current_ram

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.record_chunk()
        
    def get_peak_ram(self):
        return self.max_ram

    def get_metrics(self):
        elapsed = time.time() - self.start_time
        return elapsed, self.max_ram
