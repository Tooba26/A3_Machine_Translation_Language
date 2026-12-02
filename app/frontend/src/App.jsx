import React, { useState } from "react";
import axios from "axios";
import Box from '@mui/material/Box';
import TextField from '@mui/material/TextField';
import { Button, CircularProgress } from "@mui/material"; // Import CircularProgress
import { Table, TableContainer, TableHead, TableBody, TableRow, TableCell, Paper } from "@mui/material";

// Backend URL – override with REACT_APP_API_URL in a .env file when deploying.
const API_URL = process.env.REACT_APP_API_URL || "http://127.0.0.1:8000";

const cellHead = { fontWeight: "bold", fontSize: "1rem", color: "white", textAlign: "center", border: "1px solid white" };
const cell = { color: "white", textAlign: "center", border: "1px solid white" };
const khowarCell = { ...cell, fontSize: "1.25rem", direction: "rtl", fontFamily: "'Noto Naskh Arabic', 'Segoe UI', Tahoma, serif" };
const MODEL_NAMES = {
  general: "General Attention",
  multiplicative: "Multiplicative Attention",
  additive: "Additive Attention",
  nllb: "NLLB-200 (fine-tuned)",
};
const prettyModel = (m) => MODEL_NAMES[m] || m;

function App() {
  const [text, setText] = useState("");
  const [translations, setTranslations] = useState({});
  const [loading, setLoading] = useState(false); // State for loading
  const [dictionary, setDictionary] = useState([]);
  const [example, setExample] = useState(null);
  const [error, setError] = useState("");

  const handleTranslate = async (e) => {
    if (e) e.preventDefault(); // pressing Enter submits the form without reloading
    if (!text.trim()) return;
    setLoading(true); // Start loading
    setError("");
    try {
      const response = await axios.post(`${API_URL}/translate`, { text });
      setTranslations(response.data.translations);
      setDictionary(response.data.dictionary || []);
      setExample(response.data.similar_example || null);
    } catch (error) {
      console.error("Translation error:", error);
      setError("Could not reach the translation server. Is the FastAPI backend running on port 8000?");
    } finally {
      setLoading(false); // Stop loading when request completes
    }
  };

  return (
    <div style={{ textAlign: "center", padding: "20px" }}>
      <div style={{ display: "flex", justifyContent: "center", alignItems: "center" }}>
        <h1 className="text-primary">English to Khowar Translator</h1>
      </div>

      <div>
        <p><strong>Khowar</strong> is an Indo-Aryan language spoken in northern Pakistan, particularly in the Chitral region.</p>
        <p><strong>Chitral (Khowar: ݯھیترار, romanized: ćhitrār)</strong> is a city situated on the Chitral River in the northern area of Khyber Pakhtunkhwa, Pakistan.</p>
      </div>

      {/* Input Box */}
      <Box
        component="form"
        sx={{
          input: { color: "white" }, // Text color
          label: { color: "white" }, // Label color
          "& .MuiOutlinedInput-root": {
            "& fieldset": { borderColor: "white" }, // Border color
            "&:hover fieldset": { borderColor: "lightgray" }, // Border on hover
            "&.Mui-focused fieldset": { borderColor: "white" }, // Border when focused
          },
        }}
        noValidate
        autoComplete="off"
        onSubmit={handleTranslate}
      >
        <TextField
          id="outlined-basic"
          label="Input Text"
          variant="outlined"
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Enter text to translate"
          style={{ marginRight: "10px", padding: "4px" }}
        />
      </Box>

      {/* Translate Button with Loading Indicator */}
      <div style={{ marginTop: '10px' }}>
        <Button
          sx={{
            color: "white",
            borderColor: "white",
            backgroundColor: "rgba(255, 255, 255, 0.2)",
            "&:hover": {
              backgroundColor: "rgba(255, 255, 255, 0.3)", // Hover effect
              borderColor: "lightgray",
            },
          }}
          variant="outlined"
          onClick={handleTranslate}
          disabled={loading} // Disable button while loading
          style={{ padding: "8px 15px", fontSize: "16px" }}
        >
          {loading ? <CircularProgress size={24} color="inherit" /> : "Translate"}
        </Button>
      </div>

      {error && <p style={{ color: "#ffb4a8", marginTop: "16px" }}>{error}</p>}

      {/* Translation Table */}
      {Object.keys(translations).length > 0 && (
        <div style={{ marginTop: "20px" }}>
          <h2 style={{ textAlign: "center", color: "white" }}>Translation Results</h2>

          <TableContainer component={Paper} sx={{ width: "80%", margin: "auto", backgroundColor: "transparent", boxShadow: "none" }}>
            <Table sx={{ borderCollapse: "collapse" }}>
              <TableHead>
                <TableRow>
                  <TableCell sx={{ fontWeight: "bold", fontSize: "1rem", color: "white", textAlign: "center", border: "1px solid white" }}>
                    Model
                  </TableCell>
                  <TableCell sx={{ fontWeight: "bold", fontSize: "1rem", color: "white", textAlign: "center", border: "1px solid white" }}>
                    Translation
                  </TableCell>
                </TableRow>
              </TableHead>

              <TableBody>
                {Object.entries(translations).map(([model, translation]) => (
                  <TableRow key={model} sx={{ backgroundColor: "transparent" }}>
                    <TableCell sx={{ ...cell, fontWeight: "bold" }}>
                      {prettyModel(model)}
                    </TableCell>
                    <TableCell sx={khowarCell}>
                      {translation}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </TableContainer>
        </div>
      )}

      {/* Dictionary matches for the words in the input */}
      {dictionary.length > 0 && (
        <div style={{ marginTop: "20px" }}>
          <h2 style={{ textAlign: "center", color: "white" }}>Dictionary Matches</h2>
          <TableContainer component={Paper} sx={{ width: "80%", margin: "auto", backgroundColor: "transparent", boxShadow: "none" }}>
            <Table sx={{ borderCollapse: "collapse" }}>
              <TableHead>
                <TableRow>
                  {["English", "Khowar", "Romanization", "Part of speech", "Meaning"].map((h) => (
                    <TableCell key={h} sx={cellHead}>{h}</TableCell>
                  ))}
                </TableRow>
              </TableHead>
              <TableBody>
                {dictionary.map((d, i) => (
                  <TableRow key={i} sx={{ backgroundColor: "transparent" }}>
                    <TableCell sx={{ ...cell, fontWeight: "bold" }}>{d.english}</TableCell>
                    <TableCell sx={khowarCell}>{d.khowar}</TableCell>
                    <TableCell sx={{ ...cell, fontStyle: "italic" }}>{d.romanization}</TableCell>
                    <TableCell sx={cell}>{d.pos}</TableCell>
                    <TableCell sx={cell}>{d.gloss}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </TableContainer>
        </div>
      )}

      {/* Closest example sentence from the corpus */}
      {example && example.similarity > 0.3 && (
        <div style={{ marginTop: "20px", marginBottom: "30px" }}>
          <h2 style={{ textAlign: "center", color: "white" }}>Closest Example from the Dictionary</h2>
          <TableContainer component={Paper} sx={{ width: "80%", margin: "auto", backgroundColor: "transparent", boxShadow: "none" }}>
            <Table sx={{ borderCollapse: "collapse" }}>
              <TableBody>
                <TableRow sx={{ backgroundColor: "transparent" }}>
                  <TableCell sx={cell}>{example.english}</TableCell>
                  <TableCell sx={khowarCell}>{example.khowar}</TableCell>
                </TableRow>
              </TableBody>
            </Table>
          </TableContainer>
        </div>
      )}
    </div>
  );
}

export default App;
