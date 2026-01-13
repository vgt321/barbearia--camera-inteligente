import cv2
import numpy as np
import json
import os
from datetime import datetime, timedelta
from collections import defaultdict
import time

class BarbeariaSystem:
    def __init__(self):
        """Inicializa o sistema de contagem de clientes"""
        # Configurações de pastas
        self.pasta_dados = "dados"
        self.pasta_logs = "logs"
        self.pasta_relatorios = "relatorios"
        
        # Criar pastas se não existirem
        for pasta in [self.pasta_dados, self.pasta_logs, self.pasta_relatorios]:
            if not os.path.exists(pasta):
                os.makedirs(pasta)
        
        # Estado do sistema
        self.cliente_na_cadeira = False
        self.horario_entrada = None
        self.frame_anterior = None
        
        # NOVA: Zona de detecção da cadeira (será configurada)
        self.zona_cadeira = None
        self.configuracao_concluida = False
        
        # NOVA: Detecção de ocupação
        self.frames_ocupado = 0
        self.frames_vazio = 0
        self.FRAMES_NECESSARIOS = 15  # ~0.5 segundos a 30fps
        
        # Background subtractor para melhor detecção
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500,
            varThreshold=50,
            detectShadows=False
        )
        
        # Configurações de detecção
        self.THRESHOLD_OCUPACAO = 0.25  # 25% da área da zona ocupada
        self.MIN_AREA_CONTORNO = 5000  # Área mínima de contorno para considerar
        
        # Arquivo de dados do dia
        hoje = datetime.now().strftime("%Y-%m-%d")
        self.arquivo_dados = os.path.join(self.pasta_dados, f"atendimentos_{hoje}.json")
        self.arquivo_config = "config_zona.json"
        
        # Carregar ou criar dados do dia
        self.atendimentos_hoje = self.carregar_dados()
        
        # Tentar carregar zona salva
        self.carregar_zona()
        
        print("=" * 60)
        print("SISTEMA DE CONTAGEM DE CLIENTES - BARBEARIA")
        print("=" * 60)
        print(f"Data: {datetime.now().strftime('%d/%m/%Y')}")
        print(f"Atendimentos hoje: {len(self.atendimentos_hoje)}")
        print("=" * 60)
    
    def carregar_zona(self):
        """Carrega a zona da cadeira salva anteriormente"""
        if os.path.exists(self.arquivo_config):
            try:
                with open(self.arquivo_config, 'r') as f:
                    config = json.load(f)
                    self.zona_cadeira = config['zona_cadeira']
                    self.configuracao_concluida = True
                    print("✓ Zona da cadeira carregada com sucesso!")
            except:
                print("⚠ Arquivo de configuração inválido. Será necessário reconfigurar.")
    
    def salvar_zona(self):
        """Salva a zona da cadeira configurada"""
        with open(self.arquivo_config, 'w') as f:
            json.dump({'zona_cadeira': self.zona_cadeira}, f)
        print("✓ Zona da cadeira salva!")
    
    def configurar_zona_cadeira(self, frame):
        """Permite ao usuário desenhar a área da cadeira"""
        print("\n" + "=" * 60)
        print("CONFIGURAÇÃO DA ZONA DA CADEIRA")
        print("=" * 60)
        print("Instruções:")
        print("1. Clique e arraste para desenhar um RETÂNGULO sobre a CADEIRA")
        print("2. Desenhe apenas onde o CLIENTE vai sentar")
        print("3. IGNORE a área onde o barbeiro fica")
        print("4. Pressione ENTER quando terminar")
        print("5. Pressione 'R' para recomeçar")
        print("=" * 60 + "\n")
        
        clone = frame.copy()
        pontos = []
        desenhando = False
        
        def desenhar_retangulo(event, x, y, flags, param):
            nonlocal pontos, clone, desenhando
            
            if event == cv2.EVENT_LBUTTONDOWN:
                pontos = [(x, y)]
                desenhando = True
            
            elif event == cv2.EVENT_MOUSEMOVE and desenhando:
                temp = clone.copy()
                cv2.rectangle(temp, pontos[0], (x, y), (0, 255, 0), 2)
                cv2.putText(temp, "Arraste para definir a zona da cadeira", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow('Configurar Zona da Cadeira', temp)
            
            elif event == cv2.EVENT_LBUTTONUP:
                pontos.append((x, y))
                desenhando = False
                cv2.rectangle(clone, pontos[0], pontos[1], (0, 255, 0), 2)
                cv2.putText(clone, "Pressione ENTER para confirmar ou R para refazer", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.imshow('Configurar Zona da Cadeira', clone)
        
        cv2.namedWindow('Configurar Zona da Cadeira')
        cv2.setMouseCallback('Configurar Zona da Cadeira', desenhar_retangulo)
        
        while True:
            cv2.imshow('Configurar Zona da Cadeira', clone)
            key = cv2.waitKey(1) & 0xFF
            
            if key == 13 and len(pontos) == 2:  # ENTER
                # Ordenar pontos para ter (x1, y1, x2, y2)
                x1 = min(pontos[0][0], pontos[1][0])
                y1 = min(pontos[0][1], pontos[1][1])
                x2 = max(pontos[0][0], pontos[1][0])
                y2 = max(pontos[0][1], pontos[1][1])
                
                self.zona_cadeira = [x1, y1, x2, y2]
                self.salvar_zona()
                self.configuracao_concluida = True
                cv2.destroyWindow('Configurar Zona da Cadeira')
                break
            
            elif key == ord('r') or key == ord('R'):  # Recomeçar
                pontos = []
                clone = frame.copy()
                cv2.putText(clone, "Desenhe novamente a zona da cadeira", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                cv2.imshow('Configurar Zona da Cadeira', clone)
    
    def verificar_ocupacao_zona(self, frame):
        """Verifica se a zona da cadeira está ocupada"""
        if self.zona_cadeira is None:
            return False, 0
        
        x1, y1, x2, y2 = self.zona_cadeira
        
        # Extrair região de interesse (ROI)
        roi = frame[y1:y2, x1:x2]
        
        if roi.size == 0:
            return False, 0
        
        # Aplicar background subtraction na ROI
        fg_mask = self.bg_subtractor.apply(roi)
        
        # Limpar ruído
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        
        # Calcular área ocupada
        area_total = (x2 - x1) * (y2 - y1)
        area_ocupada = cv2.countNonZero(fg_mask)
        percentual_ocupacao = area_ocupada / area_total
        
        # Considerar ocupado se passar do threshold
        esta_ocupado = percentual_ocupacao > self.THRESHOLD_OCUPACAO
        
        return esta_ocupado, percentual_ocupacao
    
    def carregar_dados(self):
        """Carrega os dados de atendimentos do dia"""
        if os.path.exists(self.arquivo_dados):
            with open(self.arquivo_dados, 'r', encoding='utf-8') as f:
                return json.load(f)
        return []
    
    def salvar_dados(self):
        """Salva os dados de atendimentos"""
        with open(self.arquivo_dados, 'w', encoding='utf-8') as f:
            json.dump(self.atendimentos_hoje, f, indent=4, ensure_ascii=False)
    
    def registrar_log(self, mensagem):
        """Registra eventos no log"""
        hoje = datetime.now().strftime("%Y-%m-%d")
        arquivo_log = os.path.join(self.pasta_logs, f"log_{hoje}.txt")
        
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(arquivo_log, 'a', encoding='utf-8') as f:
            f.write(f"[{timestamp}] {mensagem}\n")
    
    def registrar_entrada(self):
        """Registra entrada de um cliente"""
        self.cliente_na_cadeira = True
        self.horario_entrada = datetime.now()
        
        mensagem = f"CLIENTE SENTOU - {self.horario_entrada.strftime('%H:%M:%S')}"
        print(f"\n{'='*60}")
        print(f"✓ {mensagem}")
        print(f"{'='*60}\n")
        
        self.registrar_log(mensagem)
    
    def registrar_saida(self):
        """Registra saída de um cliente e salva o atendimento"""
        if not self.cliente_na_cadeira or self.horario_entrada is None:
            return
        
        horario_saida = datetime.now()
        duracao = (horario_saida - self.horario_entrada).total_seconds() / 60
        
        # Criar registro do atendimento
        atendimento = {
            "id": len(self.atendimentos_hoje) + 1,
            "data": self.horario_entrada.strftime("%Y-%m-%d"),
            "hora_entrada": self.horario_entrada.strftime("%H:%M:%S"),
            "hora_saida": horario_saida.strftime("%H:%M:%S"),
            "duracao_minutos": round(duracao, 2)
        }
        
        # Adicionar aos atendimentos
        self.atendimentos_hoje.append(atendimento)
        self.salvar_dados()
        
        mensagem = f"CLIENTE SAIU - Duração: {duracao:.1f} min - Total hoje: {len(self.atendimentos_hoje)}"
        print(f"\n{'='*60}")
        print(f"✓ {mensagem}")
        print(f"{'='*60}\n")
        
        self.registrar_log(mensagem)
        
        # Resetar estado
        self.cliente_na_cadeira = False
        self.horario_entrada = None
    
    def gerar_relatorio_diario(self, data=None):
        """Gera relatório de um dia específico"""
        if data is None:
            data = datetime.now().strftime("%Y-%m-%d")
        
        arquivo = os.path.join(self.pasta_dados, f"atendimentos_{data}.json")
        
        if not os.path.exists(arquivo):
            print(f"Não há dados para {data}")
            return
        
        with open(arquivo, 'r', encoding='utf-8') as f:
            atendimentos = json.load(f)
        
        total = len(atendimentos)
        duracao_total = sum(a['duracao_minutos'] for a in atendimentos)
        duracao_media = duracao_total / total if total > 0 else 0
        
        print(f"\n{'='*60}")
        print(f"RELATÓRIO DIÁRIO - {datetime.strptime(data, '%Y-%m-%d').strftime('%d/%m/%Y')}")
        print(f"{'='*60}")
        print(f"Total de atendimentos: {total}")
        print(f"Tempo total: {duracao_total:.1f} minutos ({duracao_total/60:.1f} horas)")
        print(f"Tempo médio por cliente: {duracao_media:.1f} minutos")
        print(f"{'='*60}\n")
    
    def gerar_relatorio_mensal(self, mes=None, ano=None):
        """Gera relatório mensal"""
        if mes is None:
            mes = datetime.now().month
        if ano is None:
            ano = datetime.now().year
        
        total_atendimentos = 0
        total_duracao = 0
        dias_com_atendimento = 0
        
        for arquivo in os.listdir(self.pasta_dados):
            if arquivo.startswith("atendimentos_"):
                data_str = arquivo.replace("atendimentos_", "").replace(".json", "")
                try:
                    data = datetime.strptime(data_str, "%Y-%m-%d")
                    if data.month == mes and data.year == ano:
                        with open(os.path.join(self.pasta_dados, arquivo), 'r', encoding='utf-8') as f:
                            atendimentos = json.load(f)
                            if len(atendimentos) > 0:
                                total_atendimentos += len(atendimentos)
                                total_duracao += sum(a['duracao_minutos'] for a in atendimentos)
                                dias_com_atendimento += 1
                except:
                    continue
        
        media_dia = total_atendimentos / dias_com_atendimento if dias_com_atendimento > 0 else 0
        duracao_media = total_duracao / total_atendimentos if total_atendimentos > 0 else 0
        
        print(f"\n{'='*60}")
        print(f"RELATÓRIO MENSAL - {mes:02d}/{ano}")
        print(f"{'='*60}")
        print(f"Total de atendimentos: {total_atendimentos}")
        print(f"Dias trabalhados: {dias_com_atendimento}")
        print(f"Média de atendimentos por dia: {media_dia:.1f}")
        print(f"Tempo médio por cliente: {duracao_media:.1f} minutos")
        print(f"Tempo total trabalhado: {total_duracao/60:.1f} horas")
        print(f"{'='*60}\n")
    
    def gerar_relatorio_anual(self, ano=None):
        """Gera relatório anual"""
        if ano is None:
            ano = datetime.now().year
        
        total_atendimentos = 0
        total_duracao = 0
        atendimentos_por_mes = defaultdict(int)
        
        for arquivo in os.listdir(self.pasta_dados):
            if arquivo.startswith("atendimentos_"):
                data_str = arquivo.replace("atendimentos_", "").replace(".json", "")
                try:
                    data = datetime.strptime(data_str, "%Y-%m-%d")
                    if data.year == ano:
                        with open(os.path.join(self.pasta_dados, arquivo), 'r', encoding='utf-8') as f:
                            atendimentos = json.load(f)
                            qtd = len(atendimentos)
                            total_atendimentos += qtd
                            total_duracao += sum(a['duracao_minutos'] for a in atendimentos)
                            atendimentos_por_mes[data.month] += qtd
                except:
                    continue
        
        duracao_media = total_duracao / total_atendimentos if total_atendimentos > 0 else 0
        
        print(f"\n{'='*60}")
        print(f"RELATÓRIO ANUAL - {ano}")
        print(f"{'='*60}")
        print(f"Total de atendimentos: {total_atendimentos}")
        print(f"Tempo médio por cliente: {duracao_media:.1f} minutos")
        print(f"Tempo total trabalhado: {total_duracao/60:.1f} horas")
        print(f"\nAtendimentos por mês:")
        
        meses = ["Jan", "Fev", "Mar", "Abr", "Mai", "Jun", 
                 "Jul", "Ago", "Set", "Out", "Nov", "Dez"]
        
        for mes_num in range(1, 13):
            qtd = atendimentos_por_mes[mes_num]
            if qtd > 0:
                print(f"  {meses[mes_num-1]}: {qtd} atendimentos")
        
        print(f"{'='*60}\n")
    
    def executar(self):
        """Executa o sistema de monitoramento"""
        print("Inicializando câmera...")
        camera = cv2.VideoCapture(0)
        
        if not camera.isOpened():
            print("ERRO: Não foi possível abrir a câmera!")
            print("Verifique se a câmera está conectada e funcionando.")
            return
        
        print("Câmera iniciada com sucesso!")
        
        # Se não tem zona configurada, configurar agora
        if not self.configuracao_concluida:
            print("\n⚠ PRIMEIRA EXECUÇÃO: Configuração necessária!")
            time.sleep(2)
            
            # Capturar frame para configuração
            ret, frame = camera.read()
            if ret:
                self.configurar_zona_cadeira(frame)
        
        print("\n" + "="*60)
        print("SISTEMA ATIVO - Monitorando cadeira")
        print("="*60)
        print("Instruções:")
        print("- O sistema detecta apenas DENTRO da zona verde")
        print("- Pressione 'q' para sair")
        print("- Pressione 'c' para RECONFIGURAR a zona")
        print("- Pressione 'd' para relatório diário")
        print("- Pressione 'm' para relatório mensal")
        print("- Pressione 'a' para relatório anual")
        print("="*60 + "\n")
        
        try:
            while True:
                ret, frame = camera.read()
                
                if not ret:
                    print("Erro ao capturar frame")
                    break
                
                # Verificar ocupação da zona
                ocupado, percentual = self.verificar_ocupacao_zona(frame)
                
                # Lógica de contagem com confirmação
                if ocupado:
                    self.frames_ocupado += 1
                    self.frames_vazio = 0
                    
                    # Confirmar entrada após frames consecutivos
                    if self.frames_ocupado >= self.FRAMES_NECESSARIOS and not self.cliente_na_cadeira:
                        self.registrar_entrada()
                else:
                    self.frames_vazio += 1
                    self.frames_ocupado = 0
                    
                    # Confirmar saída após frames consecutivos
                    if self.frames_vazio >= self.FRAMES_NECESSARIOS and self.cliente_na_cadeira:
                        self.registrar_saida()
                
                # Desenhar interface
                if self.zona_cadeira:
                    x1, y1, x2, y2 = self.zona_cadeira
                    cor_zona = (0, 255, 0) if ocupado else (0, 165, 255)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), cor_zona, 2)
                    
                    # Mostrar percentual de ocupação
                    texto_ocupacao = f"Ocupacao: {percentual*100:.1f}%"
                    cv2.putText(frame, texto_ocupacao, (x1, y1-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, cor_zona, 2)
                
                # Status
                status = "CLIENTE NA CADEIRA" if self.cliente_na_cadeira else "AGUARDANDO CLIENTE"
                cor_status = (0, 255, 0) if self.cliente_na_cadeira else (0, 165, 255)
                
                cv2.putText(frame, status, (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, cor_status, 2)
                
                cv2.putText(frame, f"Atendimentos: {len(self.atendimentos_hoje)}",
                           (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                if self.cliente_na_cadeira and self.horario_entrada:
                    tempo = (datetime.now() - self.horario_entrada).total_seconds() / 60
                    cv2.putText(frame, f"Tempo: {tempo:.1f} min",
                               (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                cv2.imshow('Sistema Barbearia - Zona de Detecao', frame)
                
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    print("\nEncerrando sistema...")
                    break
                elif key == ord('c'):
                    print("\nReconfigurando zona...")
                    self.configurar_zona_cadeira(frame)
                elif key == ord('d'):  
                    self.gerar_relatorio_diario()
                elif key == ord('m'):
                    self.gerar_relatorio_mensal()
                elif key == ord('a'):
                    self.gerar_relatorio_anual()
        
        finally:
            camera.release()
            cv2.destroyAllWindows()
            print("Sistema encerrado.")


if __name__ == "__main__":
    sistema = BarbeariaSystem()
    sistema.executar()