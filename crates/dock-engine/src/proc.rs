#![forbid(unsafe_code)]
//! Ejecución de procesos externos con plazo acotado (hallazgo de auditoría F3-23).
//!
//! Ningún proceso externo debe poder bloquear indefinidamente el hilo que atiende una petición
//! MCP. `cofold_bridge` ya lo resolvía para el co-plegamiento con un `timeout_s` propio; este
//! módulo lleva la misma garantía al resto de la suite y fija la **política de plazos por
//! herramienta** que el hallazgo pedía decidir.
//!
//! Frente a un `Command::output()` pelado, aquí además se drenan `stdout` y `stderr` en hilos
//! aparte: si el hijo llena el búfer de la tubería mientras nadie lee, se queda bloqueado
//! escribiendo y el plazo nunca llegaría a comprobarse.
//!
//! Al vencer el plazo se mata el proceso **y todos sus descendientes** (en Linux, recorriendo
//! `/proc`; fuera de Linux, solo al hijo directo). Un `sh -c "orden; otra"` crea un nieto que
//! hereda las tuberías: matar solo a `sh` lo dejaría vivo y con ellas abiertas. Los hilos
//! lectores nunca se esperan sin límite: el plazo se cumple aunque algo siga reteniendo una
//! tubería, y entonces se devuelve `TimedOut`.

use std::io::{self, Read};
use std::process::{Child, Command, Output, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// Sondas de disponibilidad (`--version` y similares). Si no responde en segundos, está rota.
pub const PROBE_TIMEOUT_S: u64 = 10;
/// Una corrida de docking (vina/smina/gnina).
pub const DOCK_TIMEOUT_S: u64 = 3_600;
/// Repuntuación CNN de poses ya generadas.
pub const RESCORE_TIMEOUT_S: u64 = 1_800;
/// Dinámica molecular en OpenMM: puede durar horas; es el techo de `craftbio-compute`.
pub const MD_TIMEOUT_S: u64 = 86_400;

/// Descendientes (hijos, nietos…) de `raiz` según `/proc/<pid>/stat`, sin incluirla a ella.
#[cfg(target_os = "linux")]
fn descendientes(raiz: u32) -> Vec<u32> {
    let mut hijos_de: std::collections::HashMap<u32, Vec<u32>> = std::collections::HashMap::new();
    if let Ok(dir) = std::fs::read_dir("/proc") {
        for ent in dir.flatten() {
            let Some(pid) = ent.file_name().to_str().and_then(|n| n.parse::<u32>().ok()) else {
                continue;
            };
            let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) else {
                continue;
            };
            // `pid (comm) estado ppid …`: `comm` puede llevar espacios y paréntesis.
            let ppid = stat
                .rsplit_once(')')
                .and_then(|(_, r)| r.split_whitespace().nth(1))
                .and_then(|p| p.parse::<u32>().ok());
            if let Some(ppid) = ppid {
                hijos_de.entry(ppid).or_default().push(pid);
            }
        }
    }
    let mut todos = Vec::new();
    let mut pendientes = vec![raiz];
    while let Some(p) = pendientes.pop() {
        for &h in hijos_de.get(&p).into_iter().flatten() {
            todos.push(h);
            pendientes.push(h);
        }
    }
    todos
}

/// Mata a `child` y a todos sus descendientes. En Linux reúne los descendientes **antes** de
/// matar al padre (después quedarían reparentados y no habría cómo hallarlos) y repite la
/// recogida hasta que no aparecen nuevos, con un tope de vueltas por si algo se reproduce.
pub fn matar_arbol(child: &mut Child) {
    #[cfg(target_os = "linux")]
    {
        use rustix::process::{Pid, Signal, kill_process};
        let mut vistos = std::collections::HashSet::new();
        for _ in 0..10 {
            let nuevos: Vec<u32> = descendientes(child.id())
                .into_iter()
                .filter(|p| vistos.insert(*p))
                .collect();
            if nuevos.is_empty() {
                break;
            }
            for p in nuevos {
                if let Some(pid) = i32::try_from(p).ok().and_then(Pid::from_raw) {
                    let _ = kill_process(pid, Signal::KILL);
                }
            }
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

/// Ejecuta `cmd` y devuelve su salida, matando el proceso y sus descendientes si agota el plazo.
///
/// También vence si el hijo acaba pero algún descendiente sigue reteniendo `stdout`/`stderr`.
/// Devuelve `io::ErrorKind::TimedOut` cuando vence, con el nombre del programa y los segundos
/// concedidos, para que el mensaje diga qué se quedó colgado.
pub fn output_with_timeout(cmd: &mut Command, timeout: Duration) -> io::Result<Output> {
    let programa = cmd.get_program().to_string_lossy().into_owned();
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn()?;

    // Drenar las tuberías en paralelo: si no, un hijo hablador se bloquea al llenarlas.
    let salida = child.stdout.take();
    let error = child.stderr.take();
    let (tx, rx) = mpsc::channel();
    let lector = |mut tuberia: Option<Box<dyn Read + Send>>, es_salida: bool| {
        let tx = tx.clone();
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(t) = tuberia.as_mut() {
                let _ = t.read_to_end(&mut buf);
            }
            let _ = tx.send((es_salida, buf));
        });
    };
    lector(salida.map(|s| Box::new(s) as _), true);
    lector(error.map(|s| Box::new(s) as _), false);
    drop(tx);

    let vencimiento = Instant::now() + timeout;
    let vencido = || {
        io::Error::new(
            io::ErrorKind::TimedOut,
            format!(
                "{programa} superó el plazo de {} s y se ha terminado",
                timeout.as_secs()
            ),
        )
    };
    let status = loop {
        if let Some(st) = child.try_wait()? {
            break st;
        }
        if Instant::now() >= vencimiento {
            matar_arbol(&mut child);
            return Err(vencido());
        }
        std::thread::sleep(Duration::from_millis(50));
    };

    // El hijo ya acabó, pero un descendiente puede seguir con las tuberías abiertas: se espera
    // a los lectores solo hasta el vencimiento.
    let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
    for _ in 0..2 {
        let resto = vencimiento.saturating_duration_since(Instant::now());
        match rx.recv_timeout(resto) {
            Ok((true, b)) => stdout = b,
            Ok((false, b)) => stderr = b,
            Err(_) => return Err(vencido()),
        }
    }
    Ok(Output {
        status,
        stdout,
        stderr,
    })
}

/// Igual que [`output_with_timeout`], con el plazo en segundos.
pub fn output_with_timeout_s(cmd: &mut Command, segundos: u64) -> io::Result<Output> {
    output_with_timeout(cmd, Duration::from_secs(segundos))
}

#[cfg(test)]
mod tests {
    use super::*;

    type R = Result<(), Box<dyn std::error::Error>>;

    #[test]
    fn devuelve_la_salida_de_un_proceso_rapido() -> R {
        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg("printf hola; printf ay >&2");
        let out = output_with_timeout_s(&mut cmd, PROBE_TIMEOUT_S)?;
        assert!(out.status.success());
        assert_eq!(String::from_utf8_lossy(&out.stdout), "hola");
        assert_eq!(String::from_utf8_lossy(&out.stderr), "ay");
        Ok(())
    }

    #[test]
    fn mata_el_proceso_que_agota_el_plazo() -> R {
        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg("sleep 30");
        let inicio = Instant::now();
        let Err(err) = output_with_timeout(&mut cmd, Duration::from_millis(300)) else {
            return Err("debería haber vencido el plazo".into());
        };
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);
        assert!(err.to_string().contains("plazo"));
        // No espera a que el proceso acabe solo: lo mata.
        assert!(inicio.elapsed() < Duration::from_secs(5));
        Ok(())
    }

    /// Fichero temporal con el pid del nieto; se borra al soltarlo.
    struct PidFile(std::path::PathBuf);
    impl PidFile {
        fn nuevo(etiqueta: &str) -> Self {
            Self(std::env::temp_dir().join(format!(
                "dock-engine-proc-{etiqueta}-{}.pid",
                std::process::id()
            )))
        }
        fn pid(&self) -> Result<u32, Box<dyn std::error::Error>> {
            Ok(std::fs::read_to_string(&self.0)?.trim().parse()?)
        }
    }
    impl Drop for PidFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// Vivo = existe en /proc y no es zombi.
    fn vivo(pid: u32) -> bool {
        match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
            Ok(s) => s
                .rsplit(')')
                .next()
                .map(str::trim_start)
                .is_some_and(|r| !r.starts_with('Z')),
            Err(_) => false,
        }
    }

    fn espera_a_que_muera(pid: u32) -> bool {
        for _ in 0..40 {
            if !vivo(pid) {
                return true;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        false
    }

    #[test]
    fn mata_tambien_al_nieto_que_retiene_las_tuberias() -> R {
        let pf = PidFile::nuevo("nieto");
        // `sleep 30 &` + `wait`: el nieto existe siempre, sea `sh` dash o bash.
        let mut cmd = Command::new("sh");
        cmd.arg("-c")
            .arg(format!("sleep 30 & echo $! > '{}'; wait", pf.0.display()));
        let inicio = Instant::now();
        let Err(err) = output_with_timeout(&mut cmd, Duration::from_millis(500)) else {
            return Err("debería haber vencido el plazo".into());
        };
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);
        assert!(inicio.elapsed() < Duration::from_secs(5));
        let nieto = pf.pid()?;
        let muerto = espera_a_que_muera(nieto);
        if !muerto {
            let _ = Command::new("kill")
                .arg("-9")
                .arg(nieto.to_string())
                .status();
        }
        assert!(muerto, "el nieto {nieto} sigue vivo");
        Ok(())
    }

    #[test]
    fn el_plazo_se_cumple_si_el_hijo_acaba_y_un_nieto_retiene_la_tuberia() -> R {
        let pf = PidFile::nuevo("retiene");
        let mut cmd = Command::new("sh");
        cmd.arg("-c")
            .arg(format!("sleep 30 & echo $! > '{}'", pf.0.display()));
        let inicio = Instant::now();
        let res = output_with_timeout(&mut cmd, Duration::from_millis(500));
        let tardanza = inicio.elapsed();
        // Limpieza antes de afirmar: el nieto quedó huérfano y no lo alcanza el corte.
        if let Ok(nieto) = pf.pid() {
            let _ = Command::new("kill")
                .arg("-9")
                .arg(nieto.to_string())
                .status();
        }
        let Err(err) = res else {
            return Err("debería haber vencido el plazo".into());
        };
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);
        assert!(tardanza < Duration::from_secs(5), "tardó {tardanza:?}");
        Ok(())
    }

    #[test]
    fn no_se_bloquea_con_un_hijo_que_escribe_mucho() -> R {
        // Más de lo que cabe en el búfer de una tubería (64 KiB en Linux): con `output()` a
        // secas y un bucle de espera sin drenar, esto se quedaría colgado.
        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg("yes abcdefghij | head -c 1000000");
        let out = output_with_timeout_s(&mut cmd, PROBE_TIMEOUT_S)?;
        assert_eq!(out.stdout.len(), 1_000_000);
        Ok(())
    }

    #[test]
    fn un_programa_que_no_existe_da_error_y_no_cuelga() -> R {
        let mut cmd = Command::new("craftbio-no-existe-jamas");
        let Err(err) = output_with_timeout_s(&mut cmd, PROBE_TIMEOUT_S) else {
            return Err("ese programa no debería existir".into());
        };
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
        Ok(())
    }
}
