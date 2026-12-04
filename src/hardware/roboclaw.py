"""Talk to a Basicmicro RoboClaw motor controller in "packet serial" mode.

A RoboClaw is a motor driver with its own small computer. It reads the wheel encoders and
can run a velocity PID loop for each motor by itself, thousands of times per second. We send it
short binary packets over USB (or a TTL serial line) to ask "drive at this speed" or "how fast
are you going?".

Packet format (from the RoboClaw user manual, "Packet Serial"):

    write:  [address, command, data..., crc_hi, crc_lo]   -> RoboClaw answers one byte 0xFF
    read:   [address, command]                            -> RoboClaw answers [data..., crc_hi, crc_lo]

  - address: 0x80..0x87, set in Motion Studio. It lets several RoboClaws share one serial line.
  - Multi-byte numbers are big-endian (most significant byte first).
  - crc: a 16-bit CRC (CCITT polynomial 0x1021, start value 0) over every byte of the packet:
    for a read, that's the address, the command, AND the bytes the RoboClaw sent back.
    A CRC catches corrupted bytes far better than a simple sum or XOR: if any bit flips on the
    way, the CRC almost surely won't match and we throw the packet away and retry.

Units the RoboClaw uses:
  - speed: encoder counts per second (360 counts per wheel turn on this robot).
  - duty: -32767..32767 = -100%..100% of the battery voltage on the motor (open loop).
  - velocity PID gains are fixed-point: the float gain times 65536 sent as an integer.
  - QPPS: the counts/s the motor reaches at 100% duty. The RoboClaw uses it as FEEDFORWARD:
    to go at speed s it starts from duty = s / QPPS and the PID only corrects the rest.

We write our own ~small driver instead of using Basicmicro's roboclaw_3.py so that every
packet can be checked in tests with a fake serial port (tests/test_roboclaw.py), and so the
code reads as an explanation. Only the commands this project needs are here.
"""
import struct
import time

# Command numbers from the RoboClaw user manual.
CMD_SET_SERIAL_TIMEOUT = 14   # 1 byte, tenths of a second (0 = off)
CMD_READ_ENC_M1 = 16          # 4 bytes count + 1 byte status
CMD_READ_ENC_M2 = 17
CMD_READ_SPEED_M1 = 18        # 4 bytes counts/s (magnitude) + 1 byte direction (1 = backward)
CMD_READ_SPEED_M2 = 19
CMD_RESET_ENC = 20
CMD_READ_VERSION = 21         # text, ends with "\n\0"
CMD_READ_MAIN_BATTERY = 24    # 2 bytes, tenths of a volt
CMD_READ_LOGIC_BATTERY = 25
CMD_SET_VEL_PID_M1 = 28       # D, P, I, QPPS (4 bytes each; note the order!)
CMD_SET_VEL_PID_M2 = 29
CMD_DUTY_M1 = 32              # 2 bytes signed
CMD_DUTY_M2 = 33
CMD_DUTY_M1M2 = 34
CMD_SPEED_M1 = 35             # 4 bytes signed counts/s
CMD_SPEED_M2 = 36
CMD_SPEED_M1M2 = 37
CMD_SPEED_ACCEL_M1M2 = 40     # accel (4 bytes, counts/s^2), speed M1, speed M2
CMD_READ_CURRENTS = 49        # 2 bytes per motor, units of 10 mA
CMD_READ_VEL_PID_M1 = 55      # P, I, D, QPPS
CMD_READ_VEL_PID_M2 = 56
CMD_WRITE_NVM = 94            # save settings to the RoboClaw's EEPROM

ACK = 0xFF
DUTY_MAX = 32767
PID_SCALE = 65536.0           # fixed point: 16 bits after the binary point
NVM_KEY = 0xE22EAB7A          # the manual's magic number; protects against accidental writes


def crc16(data, crc=0):
    """CRC-16/CCITT (polynomial 0x1021, start 0, no reflection), the RoboClaw's checksum.

    Bit by bit: shift the running value left; whenever a 1 falls off the top, XOR in the
    polynomial. It's long division in binary arithmetic without carries, and the CRC is the
    remainder.
    """
    for byte in bytearray(data):
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def write_packet(address, command, payload=b""):
    """The bytes for a write command, CRC included."""
    body = bytes(bytearray([address, command])) + payload
    return body + struct.pack(">H", crc16(body))


class RoboClawError(IOError):
    """No answer, or an answer with a bad CRC, even after retrying."""


class RoboClaw(object):
    """One RoboClaw on one serial port. Every method retries a few times, then raises RoboClawError."""

    def __init__(self, port, address=0x80, retries=3):
        """port: an open pyserial-like object (read(n), write(b), reset_input_buffer())."""
        self.port = port
        self.address = address
        self.retries = retries

    @classmethod
    def open(cls, device, address=0x80, baud=38400, timeout=0.02):
        import serial  # pyserial; imported here so the tests don't need it
        # exclusive: Linux lets two programs open the same serial port, and then both would
        # drive the motors (e.g. the web page's WASD driving and run_real.py). With it, the
        # second open fails with "could not exclusively lock port" instead.
        try:
            port = serial.Serial(device, baud, timeout=timeout, exclusive=True)
        except serial.SerialException as e:
            if "exclusive" in str(e).lower() or "lock" in str(e).lower():
                raise RoboClawError("%s is in use by another program (run_real.py, the web "
                                    "page's Drive panel, roboclaw_test.py?)" % device)
            raise
        return cls(port, address)

    def close(self):
        self.port.close()

    # ---- low level -------------------------------------------------------------------

    def _write(self, command, payload=b""):
        packet = write_packet(self.address, command, payload)
        for _ in range(self.retries):
            self.port.reset_input_buffer()   # drop leftovers from an earlier failed exchange
            self.port.write(packet)
            ack = self.port.read(1)
            if ack and bytearray(ack)[0] == ACK:
                return
        raise RoboClawError("RoboClaw 0x%02X: no ACK for command %d" % (self.address, command))

    def _read(self, command, n_bytes):
        """Send a read command and return the n_bytes of data (CRC checked)."""
        head = bytes(bytearray([self.address, command]))
        for _ in range(self.retries):
            self.port.reset_input_buffer()
            self.port.write(head)
            reply = self.port.read(n_bytes + 2)
            if len(reply) != n_bytes + 2:
                continue
            data, crc = reply[:n_bytes], struct.unpack(">H", reply[n_bytes:])[0]
            if crc16(head + data) == crc:
                return data
        raise RoboClawError("RoboClaw 0x%02X: no valid reply to command %d (check the port, the "
                            "address, and that the RoboClaw is powered)" % (self.address, command))

    # ---- reading ---------------------------------------------------------------------

    def read_version(self):
        """Firmware version text, e.g. 'USB Roboclaw 2x7a v4.2.8'. A good 'are you there?' test."""
        head = bytes(bytearray([self.address, CMD_READ_VERSION]))
        for _ in range(self.retries):
            self.port.reset_input_buffer()
            self.port.write(head)
            text = b""
            while len(text) < 48:          # the manual's maximum length
                c = self.port.read(1)
                if not c:
                    break
                text += c
                if c == b"\0":
                    break
            crc = self.port.read(2)
            if text.endswith(b"\0") and len(crc) == 2 and \
                    crc16(head + text) == struct.unpack(">H", crc)[0]:
                return text.rstrip(b"\0").decode("ascii", "replace").strip()
        raise RoboClawError("RoboClaw 0x%02X: no version reply (check the port, the address, and "
                            "that the RoboClaw is powered)" % self.address)

    def read_main_battery(self):
        """Main (motor) battery voltage in volts."""
        return struct.unpack(">H", self._read(CMD_READ_MAIN_BATTERY, 2))[0] / 10.0

    def read_logic_battery(self):
        return struct.unpack(">H", self._read(CMD_READ_LOGIC_BATTERY, 2))[0] / 10.0

    def read_encoder(self, motor):
        """Encoder count of motor 1 or 2 (signed: counts down when the motor runs backward)."""
        cmd = CMD_READ_ENC_M1 if motor == 1 else CMD_READ_ENC_M2
        count, _status = struct.unpack(">iB", self._read(cmd, 5))
        return count

    def read_speed(self, motor):
        """Measured speed of motor 1 or 2 in encoder counts per second, signed.

        The reply is a SIGNED 32-bit speed plus a status byte. The manual calls that byte the
        direction, but we don't use it: on firmware 4.4.9 it flickers while the speed is
        positive, and using it to set the sign gave fake -10 rad/s spikes in a step test.
        The signed number alone is right in both directions."""
        cmd = CMD_READ_SPEED_M1 if motor == 1 else CMD_READ_SPEED_M2
        speed, _status = struct.unpack(">iB", self._read(cmd, 5))
        return speed

    def read_currents(self):
        """Motor currents (M1, M2) in amps."""
        m1, m2 = struct.unpack(">hh", self._read(CMD_READ_CURRENTS, 4))
        return m1 / 100.0, m2 / 100.0

    def read_velocity_pid(self, motor):
        """(P, I, D, QPPS) of the RoboClaw's own speed controller for motor 1 or 2."""
        cmd = CMD_READ_VEL_PID_M1 if motor == 1 else CMD_READ_VEL_PID_M2
        p, i, d, qpps = struct.unpack(">IIII", self._read(cmd, 16))
        return p / PID_SCALE, i / PID_SCALE, d / PID_SCALE, qpps

    # ---- writing ---------------------------------------------------------------------

    def set_serial_timeout(self, seconds):
        """Stop the motors if no command arrives for this long (0 = off). Resolution 0.1 s.

        This is the last safety layer: if the Python program freezes or the USB cable comes
        out, the RoboClaw stops by itself."""
        tenths = max(0, min(255, int(round(seconds * 10))))
        self._write(CMD_SET_SERIAL_TIMEOUT, struct.pack(">B", tenths))

    def reset_encoders(self):
        self._write(CMD_RESET_ENC)

    def duty(self, m1, m2):
        """Open loop: duty cycles -1..1 for both motors (fraction of battery voltage)."""
        d1 = max(-DUTY_MAX, min(DUTY_MAX, int(round(m1 * DUTY_MAX))))
        d2 = max(-DUTY_MAX, min(DUTY_MAX, int(round(m2 * DUTY_MAX))))
        self._write(CMD_DUTY_M1M2, struct.pack(">hh", d1, d2))

    def speed(self, m1, m2, accel=0):
        """Closed loop: target speeds in counts/s; the RoboClaw's velocity PID holds them.

        accel (counts/s^2) > 0 makes the RoboClaw ramp to the new target instead of jumping."""
        s1, s2 = int(round(m1)), int(round(m2))
        if accel > 0:
            self._write(CMD_SPEED_ACCEL_M1M2, struct.pack(">Iii", int(accel), s1, s2))
        else:
            self._write(CMD_SPEED_M1M2, struct.pack(">ii", s1, s2))

    def stop(self):
        self.duty(0.0, 0.0)

    def set_velocity_pid(self, motor, p, i, d, qpps):
        """Set the speed controller of motor 1 or 2. Not saved after power-off unless write_nvm()."""
        cmd = CMD_SET_VEL_PID_M1 if motor == 1 else CMD_SET_VEL_PID_M2
        fixed = [int(round(g * PID_SCALE)) for g in (d, p, i)]   # the manual's order: D, P, I
        if min(fixed) < 0:
            raise ValueError("PID gains must be >= 0")
        self._write(cmd, struct.pack(">IIII", fixed[0], fixed[1], fixed[2], int(qpps)))

    def write_nvm(self):
        """Save the current settings (PID, etc.) to EEPROM so they survive a power cycle."""
        self._write(CMD_WRITE_NVM, struct.pack(">I", NVM_KEY))
        time.sleep(0.1)
