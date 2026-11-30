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

use std::io::{self, Read};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

/// Sondas de disponibilidad (`--version` y similares). Si no responde en segundos, está rota.
pub const PROBE_TIMEOUT_S: u64 = 10;
/// Una corrida de docking (vina/smina/gnina).
pub const DOCK_TIMEOUT_S: u64 = 3_600;
/// Repuntuación CNN de poses ya generadas.
pub const RESCORE_TIMEOUT_S: u64 = 1_800;
/// Dinámica molecular en OpenMM: puede durar horas; es el techo de `craftbio-compute`.
pub const MD_TIMEOUT_S: u64 = 86_400;

/// Ejecuta `cmd` y devuelve su salida, matando el proceso si agota el plazo.
///
/// Devuelve `io::ErrorKind::TimedOut` cuando vence, con el nombre del programa y los segundos
/// concedidos, para que el mensaje diga qué se quedó colgado.
pub fn output_with_timeout(cmd: &mut Command, timeout: Duration) -> io::Result<Output> {
    let programa = cmd.get_program().to_string_lossy().into_owned();
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn()?;

    // Drenar las tuberías en paralelo: si no, un hijo hablador se bloquea al llenarlas.
    let mut salida = child.stdout.take();
    let mut error = child.stderr.take();
    let hilo_salida = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(s) = salida.as_mut() {
            let _ = s.read_to_end(&mut buf);
        }
        buf
    });
    let hilo_error = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(s) = error.as_mut() {
            let _ = s.read_to_end(&mut buf);
        }
        buf
    });

    let vencimiento = Instant::now() + timeout;
    let status = loop {
        if let Some(st) = child.try_wait()? {
            break st;
        }
        if Instant::now() >= vencimiento {
            let _ = child.kill();
            let _ = child.wait();
            let _ = hilo_salida.join();
            let _ = hilo_error.join();
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                format!(
                    "{programa} superó el plazo de {} s y se ha terminado",
                    timeout.as_secs()
                ),
            ));
        }
        std::thread::sleep(Duration::from_millis(50));
    };

    let stdout = hilo_salida.join().unwrap_or_default();
    let stderr = hilo_error.join().unwrap_or_default();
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
